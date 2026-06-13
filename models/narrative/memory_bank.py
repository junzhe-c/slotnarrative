"""
Object Memory Bank for SlotNarrative Stage 2 Step 4.

Two phases:
  Phase A: Presence-gated state hold (simple: visible → update, occluded → freeze)
  Phase B: Full memory bank with multi-signal re-identification

Phase B Memory Entry (per slot):
  1. slot_prototype:     EMA of slot vectors (identity appearance, momentum=0.9)
  2. traj_summary:       sliding window mean of recent observations (W=5)
  3. last_position:      centroid (cx, cy) at last visible frame
  4. last_velocity:      estimated velocity (vx, vy) from centroid diffs
  5. patch_prototype:    EMA of attention-weighted SigLIP patch features
  6. last_visible_frame: frame index when last seen (for dt in velocity prediction)

Phase B Re-ID Matching (5 signals):
  1. Identity similarity:       cosine(current_slot, stored_prototype)
  2. Position proximity:         Gaussian(current_pos, predicted_pos) where
                                 predicted_pos = last_pos + last_vel × dt
  3. State continuity:           cosine(current_state, stored_state)
  4. Patch appearance:           cosine(current_patch_feat, stored_patch_prototype)
  5. Trajectory consistency:     cosine(current_obs_window, stored_traj_summary)

Cross-slot match semantics (duplicate-oid fix):
  When a reappeared slot k_reapp matches a memory stored at a DIFFERENT slot
  best_mem_idx, the recovered object now lives at k_reapp. The memory entry is
  TRANSFERRED (prototypes / position / velocity / last_visible / traj buffer)
  to k_reapp and the source entry is CONSUMED (mem_valid=False, oid cleared).
  Without this, (a) k_reapp's memory would keep its PREVIOUS occupant's
  prototypes and EMA-contaminate the recovered identity, and (b) the stale
  entry would remain a valid candidate carrying the same oid, letting a later
  reappearing slot be issued an oid that is actively visible elsewhere — the
  same-frame duplicate-oid (co-occurrence merge) failure mode. Candidates are
  additionally filtered so a memory cannot re-issue an oid that is currently
  active on a still-visible slot.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class PresenceGatedStateHold(nn.Module):
    """
    Phase A: Simple presence-gated state persistence.

    When object is visible (p_visible > threshold): update state.
    When object is occluded/gone: hold last visible state.

    No learnable parameters.
    """

    def __init__(self, threshold: float = 0.5):
        super().__init__()
        self.threshold = threshold

    def forward(
        self,
        states: torch.Tensor,
        p_visible: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            states: (B, T, K, D_h) temporal states from TrajectoryEncoder
            p_visible: (B, T, K) visibility probability
        Returns:
            persistent_states: (B, T, K, D_h) states with occlusion hold
        """
        B, T, K, D = states.shape

        persistent = torch.zeros_like(states)
        persistent[:, 0] = states[:, 0]

        for t in range(1, T):
            visible_mask = (p_visible[:, t] > self.threshold).unsqueeze(-1)  # (B, K, 1)
            persistent[:, t] = torch.where(
                visible_mask,
                states[:, t],
                persistent[:, t - 1],
            )

        return persistent


class ObjectMemoryBank(nn.Module):
    """
    Phase B: Full memory bank with multi-signal re-identification.

    Maintains 6-field memory entries per slot and uses 5-signal matching
    for re-identifying objects after occlusion.

    No learnable parameters (all matching is cosine/Gaussian).

    Args:
        slot_dim: dimension of slot identity vectors
        state_dim: dimension of trajectory state vectors
        patch_feat_dim: dimension of patch features (vision_dim, e.g., 1152)
        obs_dim: dimension of observation vectors (e.g., 25)
        traj_summary_window: number of recent frames for trajectory summary
        ema_momentum: momentum for EMA updates (0.9 = slow update)
        w_identity: weight for identity similarity
        w_position: weight for position proximity (velocity-predicted)
        w_state: weight for state continuity
        w_patch: weight for patch appearance similarity
        w_trajectory: weight for trajectory consistency
        reid_threshold: minimum score to accept a re-ID match
        visibility_threshold: threshold for visible/occluded decision
        position_sigma: sigma for Gaussian position proximity
    """

    def __init__(
        self,
        slot_dim: int = 64,
        state_dim: int = 64,
        patch_feat_dim: int = 1152,
        obs_dim: int = 25,
        traj_summary_window: int = 5,
        ema_momentum: float = 0.9,
        w_identity: float = 0.3,
        w_position: float = 0.2,
        w_state: float = 0.2,
        w_patch: float = 0.2,
        w_trajectory: float = 0.1,
        reid_threshold: float = 0.3,
        visibility_threshold: float = 0.5,
        position_sigma: float = 0.1,
        # Scene-cut re-ID: across a shot boundary the motion-based signals
        # (position via velocity extrapolation, state continuity, trajectory
        # summary) are not just useless but actively misleading — the camera
        # changed, so the object can reappear anywhere at any scale. We DO NOT
        # cut off re-ID (the same object often persists across a cut); instead
        # we switch to appearance-dominant matching using only the slot
        # identity and SigLIP patch prototype, which stay reliable across cuts.
        w_identity_cut: float = 0.5,
        w_patch_cut: float = 0.5,
    ):
        super().__init__()
        self.slot_dim = slot_dim
        self.state_dim = state_dim
        self.patch_feat_dim = patch_feat_dim
        self.obs_dim = obs_dim
        self.traj_summary_window = traj_summary_window
        self.ema_momentum = ema_momentum
        self.w_identity = w_identity
        self.w_position = w_position
        self.w_state = w_state
        self.w_patch = w_patch
        self.w_trajectory = w_trajectory
        self.w_identity_cut = w_identity_cut
        self.w_patch_cut = w_patch_cut
        self.reid_threshold = reid_threshold
        self.visibility_threshold = visibility_threshold
        self.position_sigma = position_sigma

    def _compute_patch_features(
        self,
        attention: torch.Tensor,
        vision_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute attention-weighted mean of SigLIP patch features per slot.

        Args:
            attention: (K, N) attention map for one frame
            vision_features: (N, D_v) SigLIP patch features
        Returns:
            patch_feat: (K, D_v) per-slot patch prototype
        """
        # Normalize attention for weighted mean
        attn_sum = attention.sum(dim=-1, keepdim=True).clamp(min=1e-8)  # (K, 1)
        attn_norm = attention / attn_sum  # (K, N)
        patch_feat = torch.mm(attn_norm, vision_features)  # (K, D_v)
        return patch_feat

    def _greedy_one_to_one_match(
        self,
        score_matrix: torch.Tensor,
        threshold: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Greedy one-to-one matching on a score matrix.

        Args:
            score_matrix: (R, M) scores between reappeared slots and stored memories
            threshold: minimum score to accept a match

        Returns:
            matched_rows: indices into reappeared slots
            matched_cols: indices into stored memories
            matched_scores: matching scores for accepted pairs
        """
        if score_matrix.numel() == 0:
            empty = torch.empty(0, dtype=torch.long, device=score_matrix.device)
            empty_scores = torch.empty(0, dtype=score_matrix.dtype, device=score_matrix.device)
            return empty, empty, empty_scores

        scores = score_matrix.clone()
        matched_rows = []
        matched_cols = []
        matched_scores = []

        while scores.numel() > 0:
            flat_idx = scores.argmax()
            # IMPORTANT: clone — this is a view into `scores`; the in-place
            # `scores[row, :] = -inf` / `scores[:, col] = -inf` below would
            # otherwise overwrite the recorded score with -inf.
            best_score = scores.view(-1)[flat_idx].clone()
            if best_score <= threshold:
                break

            n_cols = scores.shape[1]
            row = flat_idx // n_cols
            col = flat_idx % n_cols

            matched_rows.append(row)
            matched_cols.append(col)
            matched_scores.append(best_score)

            scores[row, :] = float('-inf')
            scores[:, col] = float('-inf')

        if not matched_rows:
            empty = torch.empty(0, dtype=torch.long, device=score_matrix.device)
            empty_scores = torch.empty(0, dtype=score_matrix.dtype, device=score_matrix.device)
            return empty, empty, empty_scores

        return (
            torch.stack(matched_rows).long(),
            torch.stack(matched_cols).long(),
            torch.stack(matched_scores),
        )

    def forward(
        self,
        states: torch.Tensor,
        slots: torch.Tensor,
        p_visible: torch.Tensor,
        centroids: torch.Tensor,
        p_exist: Optional[torch.Tensor] = None,
        observations: Optional[torch.Tensor] = None,
        attention: Optional[torch.Tensor] = None,
        vision_features: Optional[torch.Tensor] = None,
        scene_cut_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Apply memory bank with multi-signal re-identification.

        Args:
            states: (B, T, K, D_h) temporal states from TrajectoryEncoder
            slots: (B, T, K, D_s) slot identity vectors from SA
            p_visible: (B, T, K) visibility probability
            p_exist: (B, T, K) existence probability (optional, defaults to p_visible)
            centroids: (B, T, K, 2) centroid positions (cx, cy)
            observations: (B, T, K, D_o) full observation vectors (optional, for traj_summary)
            attention: (B, T, K, N) attention maps (optional, for patch_prototype)
            vision_features: (B, T, N, D_v) raw SigLIP features (optional, for patch_prototype)
            scene_cut_mask: (B, T-1) bool. True at index i means frame i → i+1 is a
                hard cut. At a cut, re-ID is NOT disabled — instead it switches to
                appearance-dominant matching (identity + patch only), because the
                motion cues (position/state/trajectory) are unreliable across the
                shot boundary. Velocity is also reset after a cut so the spurious
                cross-shot displacement does not poison later position prediction.

        Returns:
            Dict with:
                - 'persistent_states': (B, T, K, D_h) memory-augmented states
                - 'reid_events': (B, T, K) binary, 1 where re-identification occurred
                - 'reid_scores': (B, T, K) matching score at re-ID events (0 if no re-ID)
                - 'instance_id_map': (B, T, K) long, clip-level cross-slot object
                  id per visible (b,t,k); -1 = no active object
        """
        B, T, K, D_h = states.shape
        D_s = slots.shape[-1]
        device = states.device

        # Normalize the scene-cut mask once: (B, T-1) bool on the right device.
        # cut_at_frame[b, t] (t>=1) == True means the transition (t-1)->t is a cut.
        cut_mask = None
        if scene_cut_mask is not None and scene_cut_mask.numel() > 0:
            cut_mask = scene_cut_mask.to(device=device, dtype=torch.bool)
            if cut_mask.dim() == 1:
                cut_mask = cut_mask.unsqueeze(0).expand(B, -1)
            cut_mask = cut_mask[:, : max(T - 1, 0)]

        use_patch = attention is not None and vision_features is not None
        use_obs = observations is not None
        if p_exist is None:
            p_exist = p_visible

        persistent = torch.zeros_like(states)
        reid_events = torch.zeros(B, T, K, device=device)
        reid_scores = torch.zeros(B, T, K, device=device)
        new_object_events = torch.zeros(B, T, K, device=device)
        # Clip-level instance id per (b,t,k): the Memory Bank's TRUE cross-slot
        # object id (slot_object_ids), which already resolves disappear→reappear
        # AND cross-cut re-ID. -1 = no active object. This is what the inventory
        # SHOULD use as the object identity, instead of the per-slot lifecycle
        # counter that inflates one real object into many uids.
        instance_id_map = torch.full((B, T, K), -1, device=device, dtype=torch.long)
        # Batch-level diagnostics for re-id pipeline.
        reid_reappeared_total = torch.zeros((), device=device)
        reid_with_memory_candidates_total = torch.zeros((), device=device)
        reid_candidate_pairs_total = torch.zeros((), device=device)
        reid_matched_total = torch.zeros((), device=device)
        reid_row_above_threshold_total = torch.zeros((), device=device)
        reid_row_best_score_sum = torch.zeros((), device=device)
        reid_row_best_score_count = torch.zeros((), device=device)
        # Object-level diagnostics (deduplicated by pseudo object id per frame).
        object_count_total = torch.zeros((), device=device)
        object_exist_ratio_sum = torch.zeros((), device=device)
        object_visible_ratio_sum = torch.zeros((), device=device)
        object_ratio_count = torch.zeros((), device=device)

        for b in range(B):
            # ============================================================
            # Initialize 6-field memory entries from frame 0
            # ============================================================

            # 1. slot_prototype: EMA of slot vectors
            mem_slot_proto = slots[b, 0].clone()  # (K, D_s)

            # 2. traj_summary: sliding window of observations
            if use_obs:
                # Initialize obs buffer: (K, W, D_o), fill with frame 0 obs
                obs_buffer = observations[b, 0].unsqueeze(1).expand(
                    K, self.traj_summary_window, -1
                ).clone()  # (K, W, D_o)
                mem_traj_summary = obs_buffer.mean(dim=1)  # (K, D_o)
                obs_write_idx = torch.zeros(K, dtype=torch.long, device=device)  # circular buffer pointer
            else:
                mem_traj_summary = None

            # 3. last_position: centroid
            mem_position = centroids[b, 0].clone()  # (K, 2)

            # 4. last_velocity: estimated from centroid diffs (zero at init)
            mem_velocity = torch.zeros(K, 2, device=device)

            # 5. patch_prototype: attention-weighted SigLIP features
            if use_patch:
                mem_patch_proto = self._compute_patch_features(
                    attention[b, 0], vision_features[b, 0]
                )  # (K, D_v)
            else:
                mem_patch_proto = None

            # 6. last_visible_frame
            mem_last_visible = torch.zeros(K, dtype=torch.long, device=device)

            # State memory
            mem_state = states[b, 0].clone()  # (K, D_h)
            mem_valid = (p_visible[b, 0] > self.visibility_threshold)  # (K,)
            # Per-slot object id stored IN the memory entry — survives
            # slot_object_ids being cleared when p_exist drops, so re-ID can
            # restore the true clip-level id from mem_object_id[best_mem_idx].
            mem_object_id = torch.full((K,), -1, dtype=torch.long, device=device)

            persistent[b, 0] = states[b, 0]
            was_visible = (p_visible[b, 0] > self.visibility_threshold)
            # slot -> pseudo object id. -1 means no active object for this slot.
            slot_object_ids = [-1 for _ in range(K)]
            object_exist_frames = []
            object_visible_frames = []

            def _new_object_id():
                object_exist_frames.append(0)
                object_visible_frames.append(0)
                return len(object_exist_frames) - 1

            # Frame 0: mint ids only for visible slots (matches inventory semantics).
            visible0 = (p_visible[b, 0] > self.visibility_threshold).tolist()
            for k in range(K):
                if visible0[k]:
                    oid = _new_object_id()
                    slot_object_ids[k] = oid
                    mem_object_id[k] = oid
            frame_visible_ids = {
                slot_object_ids[k] for k in range(K)
                if slot_object_ids[k] >= 0 and visible0[k]
            }
            for oid in frame_visible_ids:
                object_exist_frames[oid] += 1
                object_visible_frames[oid] += 1
            # Snapshot frame-0 instance ids (visible slots only).
            for k in range(K):
                if visible0[k] and slot_object_ids[k] >= 0:
                    instance_id_map[b, 0, k] = slot_object_ids[k]

            for t in range(1, T):
                # Is the transition (t-1) -> t a hard scene cut? At a cut, re-ID
                # switches to appearance-dominant weighting and velocity resets.
                is_cut_t = bool(cut_mask[b, t - 1].item()) if cut_mask is not None else False

                is_visible = (p_visible[b, t] > self.visibility_threshold)
                is_exist = (p_exist[b, t] > 0.5)

                reappeared = (~was_visible) & is_visible
                disappeared = was_visible & (~is_visible)
                still_visible = was_visible & is_visible
                still_invisible = (~was_visible) & (~is_visible)

                # ============================================================
                # Handle re-appeared slots: 5-signal re-ID matching
                # ============================================================
                if reappeared.any():
                    reapp_indices = torch.where(reappeared)[0]
                    num_reapp = reapp_indices.numel()
                    reid_reappeared_total = reid_reappeared_total + float(num_reapp)
                    # Re-ID candidates should be stored but not currently visible,
                    # otherwise a reappeared slot can collide with an actively tracked object.
                    stored_mask = mem_valid & (~is_visible)

                    # DUPLICATE-OID GUARD: never offer a memory whose oid is
                    # already active on a still-visible slot. Re-issuing such an
                    # oid would create two visible slots sharing one id in the
                    # SAME frame (the co-occurrence merge failure). Stale
                    # duplicates should not exist after the transfer/consume fix
                    # below, but this guard is cheap defense in depth.
                    if stored_mask.any():
                        active_oids = {
                            slot_object_ids[k] for k in range(K)
                            if slot_object_ids[k] >= 0 and bool(still_visible[k].item())
                        }
                        if active_oids:
                            for k in range(K):
                                if bool(stored_mask[k].item()) and \
                                        int(mem_object_id[k].item()) in active_oids:
                                    stored_mask[k] = False

                    if stored_mask.any():
                        stored_indices = torch.where(stored_mask)[0]
                        num_stored = stored_indices.numel()
                        reid_with_memory_candidates_total = (
                            reid_with_memory_candidates_total + float(num_reapp)
                        )
                        reid_candidate_pairs_total = (
                            reid_candidate_pairs_total + float(num_reapp * num_stored)
                        )
                        score_matrix = torch.empty(num_reapp, num_stored, device=device)

                        stored_ids = F.normalize(mem_slot_proto[stored_indices], dim=-1)
                        stored_st = F.normalize(mem_state[stored_indices], dim=-1)
                        if use_patch and mem_patch_proto is not None:
                            stored_patch_n = F.normalize(mem_patch_proto[stored_indices], dim=-1)
                        else:
                            stored_patch_n = None
                        if use_obs and mem_traj_summary is not None:
                            stored_traj_n = F.normalize(mem_traj_summary[stored_indices], dim=-1)
                        else:
                            stored_traj_n = None

                        for r, k_reapp in enumerate(reapp_indices):
                            # Signal 1: Identity similarity (cosine)
                            curr_id = F.normalize(slots[b, t, k_reapp], dim=-1)
                            sim_identity = torch.mv(stored_ids, curr_id)

                            # Signal 2: Position proximity with velocity prediction
                            curr_pos = centroids[b, t, k_reapp]  # (2,)
                            dt = (t - mem_last_visible[stored_indices]).float().clamp(min=1).unsqueeze(-1)  # (M, 1)
                            predicted_pos = mem_position[stored_indices] + mem_velocity[stored_indices] * dt  # (M, 2)
                            predicted_pos = predicted_pos.clamp(0, 1)  # keep in [0, 1] range
                            dist_sq = ((curr_pos - predicted_pos) ** 2).sum(dim=-1)
                            sim_position = torch.exp(-dist_sq / (2 * self.position_sigma ** 2))

                            # Signal 3: State continuity (cosine)
                            curr_st = F.normalize(states[b, t, k_reapp], dim=-1)
                            sim_state = torch.mv(stored_st, curr_st)

                            # Signal 4: Patch appearance (cosine)
                            if use_patch and mem_patch_proto is not None and stored_patch_n is not None:
                                curr_patch = self._compute_patch_features(
                                    attention[b, t, k_reapp:k_reapp+1],
                                    vision_features[b, t],
                                ).squeeze(0)  # (D_v,)
                                curr_patch_n = F.normalize(curr_patch, dim=-1)
                                sim_patch = torch.mv(stored_patch_n, curr_patch_n)
                            else:
                                sim_patch = torch.zeros_like(sim_identity)

                            # Signal 5: Trajectory consistency (cosine of obs summary)
                            if use_obs and mem_traj_summary is not None and stored_traj_n is not None:
                                curr_obs_n = F.normalize(observations[b, t, k_reapp], dim=-1)
                                sim_traj = torch.mv(stored_traj_n, curr_obs_n)
                            else:
                                sim_traj = torch.zeros_like(sim_identity)

                            # Combined weighted score.
                            # Normal frames: full 5-signal weighting.
                            # Scene-cut frames: motion cues (position/state/
                            # trajectory) are unreliable across the shot
                            # boundary — the camera changed — so we match on
                            # appearance only (slot identity + SigLIP patch),
                            # renormalized to keep the score scale comparable
                            # to the reid_threshold. This still lets the SAME
                            # object re-ID across a cut, while a genuinely new
                            # object falls below threshold and becomes a new id.
                            if is_cut_t:
                                wn = self.w_identity_cut + self.w_patch_cut
                                wn = wn if wn > 1e-6 else 1.0
                                score_matrix[r] = (
                                    (self.w_identity_cut / wn) * sim_identity +
                                    (self.w_patch_cut / wn) * sim_patch
                                )
                            else:
                                wn = (
                                    self.w_identity + self.w_position +
                                    self.w_state + self.w_patch +
                                    self.w_trajectory
                                )
                                wn = wn if wn > 1e-6 else 1.0
                                score_matrix[r] = (
                                    (self.w_identity / wn) * sim_identity +
                                    (self.w_position / wn) * sim_position +
                                    (self.w_state / wn) * sim_state +
                                    (self.w_patch / wn) * sim_patch +
                                    (self.w_trajectory / wn) * sim_traj
                                )

                        row_best_scores = score_matrix.max(dim=1).values
                        reid_row_best_score_sum = reid_row_best_score_sum + row_best_scores.sum()
                        reid_row_best_score_count = reid_row_best_score_count + float(num_reapp)
                        reid_row_above_threshold_total = (
                            reid_row_above_threshold_total
                            + (row_best_scores > self.reid_threshold).float().sum()
                        )

                        matched_rows, matched_cols, matched_scores = self._greedy_one_to_one_match(
                            score_matrix,
                            self.reid_threshold,
                        )
                        reid_matched_total = reid_matched_total + float(matched_rows.numel())

                        matched_reapp = set()
                        for row, col, score in zip(matched_rows.tolist(), matched_cols.tolist(), matched_scores.tolist()):
                            k_reapp = int(reapp_indices[row].item())
                            best_mem_idx = int(stored_indices[col].item())
                            restored_oid = int(mem_object_id[best_mem_idx].item())
                            if restored_oid < 0:
                                restored_oid = _new_object_id()
                            slot_object_ids[k_reapp] = restored_oid
                            mem_object_id[k_reapp] = restored_oid
                            # Blend the restored memory with the current-frame
                            # state via EMA. Rationale:
                            #   - Pure `mem_state[best_mem_idx]` ignores the
                            #     reappearance observation — memory never
                            #     absorbs new info on re-ID frames.
                            #   - Pure `states[b, t, k_reapp]` throws away the
                            #     pre-occlusion state that re-ID just recovered.
                            # EMA blend uses the same ema_momentum as other
                            # memory fields (slot_proto, patch_proto, etc.).
                            alpha_reid = self.ema_momentum
                            blended = (
                                alpha_reid * mem_state[best_mem_idx]
                                + (1 - alpha_reid) * states[b, t, k_reapp]
                            )
                            persistent[b, t, k_reapp] = blended

                            if best_mem_idx != k_reapp:
                                # ---- Cross-slot match: TRANSFER then CONSUME ----
                                # The recovered object now lives at slot k_reapp.
                                # Transfer its memory fields there so:
                                #   (a) the visible-update EMA below blends new
                                #       content into the RECOVERED object's
                                #       prototypes, not into the prototypes of
                                #       slot k_reapp's previous occupant
                                #       (identity contamination), and
                                #   (b) velocity/dt math uses THIS object's last
                                #       position and frame, not the previous
                                #       occupant's.
                                mem_slot_proto[k_reapp] = mem_slot_proto[best_mem_idx].clone()
                                mem_state[k_reapp] = blended
                                mem_position[k_reapp] = mem_position[best_mem_idx].clone()
                                mem_velocity[k_reapp] = mem_velocity[best_mem_idx].clone()
                                mem_last_visible[k_reapp] = mem_last_visible[best_mem_idx].clone()
                                if use_patch and mem_patch_proto is not None:
                                    mem_patch_proto[k_reapp] = mem_patch_proto[best_mem_idx].clone()
                                if use_obs and mem_traj_summary is not None:
                                    mem_traj_summary[k_reapp] = mem_traj_summary[best_mem_idx].clone()
                                    obs_buffer[k_reapp] = obs_buffer[best_mem_idx].clone()
                                    obs_write_idx[k_reapp] = obs_write_idx[best_mem_idx].clone()
                                # Consume the source entry: it must NOT remain a
                                # re-ID candidate carrying the same oid, or a
                                # later reappearing slot could be issued an oid
                                # that is actively visible — the same-frame
                                # duplicate-oid failure mode.
                                mem_valid[best_mem_idx] = False
                                mem_object_id[best_mem_idx] = -1
                            else:
                                # Same-slot match: keep the entry fresh.
                                mem_state[best_mem_idx] = blended

                            reid_events[b, t, k_reapp] = 1.0
                            reid_scores[b, t, k_reapp] = score
                            matched_reapp.add(k_reapp)

                        for k_reapp in reapp_indices.tolist():
                            if k_reapp not in matched_reapp:
                                if bool(is_exist[k_reapp].item()):
                                    new_oid = _new_object_id()
                                    slot_object_ids[k_reapp] = new_oid
                                    mem_object_id[k_reapp] = new_oid
                                else:
                                    slot_object_ids[k_reapp] = -1
                                persistent[b, t, k_reapp] = states[b, t, k_reapp]
                                new_object_events[b, t, k_reapp] = 1.0
                    else:
                        for k_reapp in reapp_indices.tolist():
                            if bool(is_exist[k_reapp].item()):
                                new_oid = _new_object_id()
                                slot_object_ids[k_reapp] = new_oid
                                mem_object_id[k_reapp] = new_oid
                            else:
                                slot_object_ids[k_reapp] = -1
                        persistent[b, t, reapp_indices] = states[b, t, reapp_indices]
                        new_object_events[b, t, reapp_indices] = 1.0

                # ============================================================
                # Handle continuously visible: update state + EMA memory
                # ============================================================
                if still_visible.any():
                    vis_indices = torch.where(still_visible)[0]
                    persistent[b, t, vis_indices] = states[b, t, vis_indices]

                # ============================================================
                # Handle still invisible: hold state
                # ============================================================
                if still_invisible.any():
                    invis_indices = torch.where(still_invisible)[0]
                    persistent[b, t, invis_indices] = persistent[b, t - 1, invis_indices]

                # ============================================================
                # Handle disappeared: freeze to memory
                # ============================================================
                if disappeared.any():
                    dis_indices = torch.where(disappeared)[0]
                    persistent[b, t, dis_indices] = persistent[b, t - 1, dis_indices]

                # ============================================================
                # Update memory for ALL currently visible slots (EMA + buffers)
                # ============================================================
                if is_visible.any():
                    vis_indices = torch.where(is_visible)[0]

                    # 1. EMA update slot_prototype
                    alpha = self.ema_momentum
                    mem_slot_proto[vis_indices] = (
                        alpha * mem_slot_proto[vis_indices] +
                        (1 - alpha) * slots[b, t, vis_indices]
                    )

                    # 2. Update trajectory summary (circular buffer)
                    if use_obs:
                        for k in vis_indices:
                            idx = obs_write_idx[k] % self.traj_summary_window
                            obs_buffer[k, idx] = observations[b, t, k]
                            obs_write_idx[k] = obs_write_idx[k] + 1
                        mem_traj_summary[vis_indices] = obs_buffer[vis_indices].mean(dim=1)

                    # 3. Update velocity (before updating position)
                    old_pos = mem_position[vis_indices]
                    new_pos = centroids[b, t, vis_indices]
                    dt_vis = (t - mem_last_visible[vis_indices]).float().clamp(min=1).unsqueeze(-1)
                    if is_cut_t:
                        # Across a cut the displacement old_pos -> new_pos spans
                        # a shot boundary and is NOT physical motion. Using it
                        # would inject a huge spurious velocity that corrupts
                        # position prediction for many subsequent frames. Reset
                        # velocity to zero and let it re-accumulate within the
                        # new shot; position still jumps to the new location.
                        mem_velocity[vis_indices] = torch.zeros_like(mem_velocity[vis_indices])
                    else:
                        new_vel = (new_pos - old_pos) / dt_vis
                        # EMA smooth velocity
                        mem_velocity[vis_indices] = 0.5 * mem_velocity[vis_indices] + 0.5 * new_vel

                    # 4. Update position
                    mem_position[vis_indices] = new_pos

                    # 5. EMA update patch_prototype
                    if use_patch:
                        curr_patch_all = self._compute_patch_features(
                            attention[b, t, vis_indices],
                            vision_features[b, t],
                        )  # (num_vis, D_v)
                        mem_patch_proto[vis_indices] = (
                            alpha * mem_patch_proto[vis_indices] +
                            (1 - alpha) * curr_patch_all
                        )

                    # 6. Update last_visible_frame
                    mem_last_visible[vis_indices] = t

                    # Update state memory
                    mem_state[vis_indices] = persistent[b, t, vis_indices]
                    mem_valid[vis_indices] = True
                    for k in vis_indices.tolist():
                        if slot_object_ids[k] >= 0:
                            mem_object_id[k] = slot_object_ids[k]

                # Clear slot assignment when object no longer exists; do NOT
                # clear mem_object_id — re-ID reads it from the memory entry.
                for k in range(K):
                    if not bool(is_exist[k].item()):
                        slot_object_ids[k] = -1
                    elif bool(is_visible[k].item()) and slot_object_ids[k] < 0:
                        new_oid = _new_object_id()
                        slot_object_ids[k] = new_oid
                        mem_object_id[k] = new_oid

                frame_visible_ids = {
                    slot_object_ids[k] for k in range(K)
                    if slot_object_ids[k] >= 0 and bool(is_visible[k].item())
                }
                for oid in frame_visible_ids:
                    object_exist_frames[oid] += 1
                    object_visible_frames[oid] += 1

                # Snapshot: visible slots only (aligns with object_index_map).
                for k in range(K):
                    if bool(is_visible[k].item()) and slot_object_ids[k] >= 0:
                        instance_id_map[b, t, k] = slot_object_ids[k]

                was_visible = is_visible

            num_objects = len(object_exist_frames)
            if num_objects > 0:
                object_count_total = object_count_total + float(num_objects)
                for oid in range(num_objects):
                    object_exist_ratio_sum = (
                        object_exist_ratio_sum + (object_exist_frames[oid] / float(T))
                    )
                    object_visible_ratio_sum = (
                        object_visible_ratio_sum + (object_visible_frames[oid] / float(T))
                    )
                object_ratio_count = object_ratio_count + float(num_objects)

        return {
            'persistent_states': persistent,
            'reid_events': reid_events,
            'reid_scores': reid_scores,
            'new_object_events': new_object_events,
            'instance_id_map': instance_id_map,
            'reid_reappeared_total': reid_reappeared_total,
            'reid_with_memory_candidates_total': reid_with_memory_candidates_total,
            'reid_candidate_pairs_total': reid_candidate_pairs_total,
            'reid_matched_total': reid_matched_total,
            'reid_row_above_threshold_total': reid_row_above_threshold_total,
            'reid_row_best_score_sum': reid_row_best_score_sum,
            'reid_row_best_score_count': reid_row_best_score_count,
            'object_count_total': object_count_total,
            'object_exist_ratio_sum': object_exist_ratio_sum,
            'object_visible_ratio_sum': object_visible_ratio_sum,
            'object_ratio_count': object_ratio_count,
        }
