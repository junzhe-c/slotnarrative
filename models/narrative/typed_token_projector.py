"""
Stage 3 typed token projector — clip-level inventory driven by Memory Bank.

The key simplification: Memory Bank Phase B already decides at each frame
whether a reappeared slot is an old object (reid_event) or a new object
(new_object_event).  ``vqa_model.encode_video()`` converts these signals
into an ``object_index_map (B, T, K)`` that assigns a clip-level unique
object ID u ∈ {0, 1, ..., U-1} to each visible (t, k) position.

This module simply:
  1. Reads object_index_map to know which (t,k) belongs to which object u.
  2. Aggregates slot vectors per object → identity prototype.
  3. Aggregates state features per object per segment → state token.
  4. Projects to LLM dimension with type/object/segment embeddings.

No run extraction, no cosine matching, no Union-Find.  All the hard
identity logic lives in Memory Bank where it belongs.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TypedObjectTokenProjector(nn.Module):
    """
    Project full-video object-centric representations into typed LLM tokens.

    Inputs:
        slots_seq:         (B, T, K, slot_dim)
        states_seq:        (B, T, K, traj_dim)
        observations_seq:  (B, T, K, obs_dim)
        p_visible_seq:     (B, T, K)
        event_flags_seq:   (B, T, K, event_dim)
        object_index_map:  (B, T, K) long, -1 = no object, ≥0 = unique ID u

    Outputs:
        object_tokens:  (B, M_max*(1+J), llm_dim)
        token_mask:     (B, M_max*(1+J))
    """

    def __init__(
        self,
        slot_dim: int = 64,
        traj_dim: int = 64,
        obs_dim: int = 25,
        event_dim: int = 2,
        llm_dim: int = 3584,
        proj_hidden_dim: Optional[int] = None,
        num_proj_layers: int = 2,
        max_objects: int = 11,
        num_segments: int = 4,
        visibility_threshold: float = 0.5,
        segmentation_strategy: str = "uniform",
        importance_protect_radius: int = 4,
        importance_search_radius: int = 6,
        min_segment_len: int = 2,
        w_reid: float = 1.0,
        w_visible_change: float = 0.75,
        w_state_change: float = 0.5,
        # ---- Fragment filtering for inventory selection ----
        # A fragmented slot (background texture broken into scattered tiles) can
        # still be "visible" enough to enter the inventory under the old
        # visibility-only importance, polluting both the object list the LLM
        # sees and the identity prototype. We gate each (t,k) by an objectness
        # score derived from the observation's mass / peak / entropy — the SAME
        # mass×(1-entropy) reliability used by the Stage-2 traj_pred — so
        # scattered slots contribute less to prototypes and rank lower in the
        # top-M prune. Disabled (mode="none") reproduces the old behaviour.
        frag_filter_mode: str = "mass_entropy",   # "none" | "mass_entropy" | "peak"
        frag_weight_floor: float = 0.1,           # min per-frame weight (soft, never 0)
        frag_obs_mass_idx: int = 2,
        frag_obs_peak_idx: int = 6,
        frag_obs_entropy_idx: int = 7,
        # ---- Identity / appearance source (Plan A) ----
        # The slot-content probe showed slot vectors carry channel-dominated
        # geometry: appearance is linearly decodable (R²≈0.48) but invisible
        # to cosine (B−C≈0.03), and cross-slot averaging of near-orthogonal
        # slot vectors dilutes what little content there is. So the identity
        # prototype source is switched to the attention-pooled SigLIP patch
        # feature — the TRUE appearance (1152-d) of whatever the slot tracks.
        #   "pooled_patch": identity = pooled SigLIP appearance (default)
        #   "slot":         identity = slot vectors (legacy, for ablation)
        identity_source: str = "pooled_patch",
        appearance_dim: int = 1152,               # raw SigLIP hidden size
        # Append the per-frame pooled appearance to state features so each
        # segment token also carries "what this object LOOKS like in segment j"
        # (color/texture/semantics), not just geometry statistics.
        use_state_appearance: bool = True,
        # ---- P0 token-interface fixes (first-principles stage analysis) ----
        # decouple_state_appearance: the state feature concat is 92-d geometry
        # (traj+obs+visibility+events) + 1152-d appearance. A single LayerNorm +
        # MLP lets the 1152-d appearance block (93% of the input) dominate the
        # normalization statistics and the linear capacity, drowning the
        # geometry/motion signal that Temporal/Spatial/Motion questions need.
        # When True, geometry and appearance get SEPARATE LayerNorm + projection
        # heads, summed into the state token — each gets full capacity and its
        # own normalization, so geometry is no longer dimension-drowned.
        decouple_state_appearance: bool = False,
        # spatial_pos_token: there is no explicit spatial-position token; "where"
        # only survives as the centroid buried in the 25-d observation and pooled
        # away. The centroid (cx,cy)∈[0,1]² IS computed upstream
        # (observations[...,0:2]); this adds a learned embedding of the
        # per-segment-mean centroid to each state token, exposing object location
        # to the LLM. Provably uses information already present in the features.
        spatial_pos_token: bool = False,
    ):
        super().__init__()

        self.slot_dim = slot_dim
        self.traj_dim = traj_dim
        self.obs_dim = obs_dim
        self.event_dim = event_dim
        self.llm_dim = llm_dim
        self.max_objects = max_objects
        self.num_segments = num_segments
        self.visibility_threshold = visibility_threshold
        self.segmentation_strategy = segmentation_strategy
        self.importance_protect_radius = importance_protect_radius
        self.importance_search_radius = importance_search_radius
        self.min_segment_len = max(1, min_segment_len)
        self.w_reid = w_reid
        self.w_visible_change = w_visible_change
        self.w_state_change = w_state_change
        self.frag_filter_mode = frag_filter_mode
        self.frag_weight_floor = float(frag_weight_floor)
        self.frag_obs_mass_idx = frag_obs_mass_idx
        self.frag_obs_peak_idx = frag_obs_peak_idx
        self.frag_obs_entropy_idx = frag_obs_entropy_idx
        assert identity_source in ("pooled_patch", "slot"), identity_source
        self.identity_source = identity_source
        self.appearance_dim = appearance_dim
        self.use_state_appearance = use_state_appearance

        if proj_hidden_dim is None:
            proj_hidden_dim = llm_dim

        self.state_input_dim = traj_dim + obs_dim + 1 + event_dim
        if self.use_state_appearance:
            self.state_input_dim += appearance_dim

        # Identity head input: pooled SigLIP appearance (Plan A) or slot vector.
        self.id_input_dim = appearance_dim if identity_source == "pooled_patch" else slot_dim

        self.id_norm = nn.LayerNorm(self.id_input_dim)
        self.state_norm = nn.LayerNorm(self.state_input_dim)
        self.project_id = self._build_mlp(
            self.id_input_dim, llm_dim, proj_hidden_dim, num_proj_layers)
        self.project_state = self._build_mlp(
            self.state_input_dim, llm_dim, proj_hidden_dim, num_proj_layers)

        # ---- P0: geometry / appearance decoupling ----
        # geometry block = [traj, obs, p_visible, events]; appearance is the tail.
        self.geom_dim = traj_dim + obs_dim + 1 + event_dim
        self.decouple_state_appearance = bool(decouple_state_appearance)
        if self.decouple_state_appearance:
            self.state_norm_geom = nn.LayerNorm(self.geom_dim)
            self.project_state_geom = self._build_mlp(
                self.geom_dim, llm_dim, proj_hidden_dim, num_proj_layers)
            if self.use_state_appearance:
                self.state_norm_appear = nn.LayerNorm(appearance_dim)
                self.project_state_appear = self._build_mlp(
                    appearance_dim, llm_dim, proj_hidden_dim, num_proj_layers)

        # ---- P0: explicit spatial-position token ----
        # centroid (cx,cy) lives at observations[...,0:2], i.e. within the geom
        # block at offset traj_dim. Embed it to llm_dim and add to state tokens.
        self.spatial_pos_token = bool(spatial_pos_token)
        self.centroid_offset = traj_dim  # index of cx within the geom/state block
        if self.spatial_pos_token:
            self.spatial_embed = nn.Sequential(
                nn.Linear(2, llm_dim), nn.GELU(), nn.Linear(llm_dim, llm_dim))

        self.type_embed_id = nn.Parameter(torch.zeros(1, 1, llm_dim))
        self.type_embed_state = nn.Parameter(torch.zeros(1, 1, llm_dim))
        self.object_embed = nn.Parameter(torch.zeros(1, max_objects, llm_dim))
        self.segment_embed = nn.Parameter(torch.zeros(1, num_segments, 1, llm_dim))
        nn.init.normal_(self.type_embed_id, std=0.02)
        nn.init.normal_(self.type_embed_state, std=0.02)
        nn.init.normal_(self.object_embed, std=0.02)
        nn.init.normal_(self.segment_embed, std=0.02)

    @staticmethod
    def _build_mlp(in_d, out_d, hid_d, n):
        if n == 1:
            return nn.Linear(in_d, out_d)
        layers = [nn.Linear(in_d, hid_d), nn.GELU()]
        for _ in range(n - 2):
            layers += [nn.Linear(hid_d, hid_d), nn.GELU()]
        layers.append(nn.Linear(hid_d, out_d))
        return nn.Sequential(*layers)

    def _compute_objectness(self, observations_seq: torch.Tensor):
        """Per-(b,t,k) objectness in [0,1]; high=clean object, low=fragment.

        Returns None when filtering is disabled (reproduces old behaviour).

        - "mass_entropy": mass × (1 - entropy). Same reliability signal as the
          Stage-2 traj_pred. A fragment has low mass and/or high (scattered)
          entropy → low objectness.
        - "peak": max-attention concentration. A fragment's attention has no
          strong peak → low objectness.
        Both are min-max normalized per (b) over its (t,k) so the score is a
        relative within-clip ranking robust to absolute-scale drift.
        """
        if self.frag_filter_mode == "none":
            return None

        if self.frag_filter_mode == "peak":
            raw = observations_seq[..., self.frag_obs_peak_idx]            # (B,T,K)
        else:  # "mass_entropy"
            mass = observations_seq[..., self.frag_obs_mass_idx]          # (B,T,K)
            entropy = observations_seq[..., self.frag_obs_entropy_idx]
            raw = mass * (1.0 - entropy.clamp(0.0, 1.0))

        raw = raw.clamp(min=0.0)
        # Per-sample min-max normalize to [0,1] (relative within-clip ranking).
        B = raw.shape[0]
        flat = raw.reshape(B, -1)
        lo = flat.min(dim=1, keepdim=True).values
        hi = flat.max(dim=1, keepdim=True).values
        norm = (flat - lo) / (hi - lo).clamp(min=1e-6)
        return norm.reshape(raw.shape)

    # ------------------------------------------------------------------ #
    #  Inventory from object_index_map (vectorised gather)
    # ------------------------------------------------------------------ #

    def _build_inventory(
        self,
        slots: torch.Tensor,           # (T, K, D_id) identity feature source:
                                       #   pooled SigLIP appearance (Plan A) or
                                       #   slot vectors (legacy ablation)
        state_feats: torch.Tensor,      # (T, K, D_g)
        p_visible: torch.Tensor,        # (T, K)
        obj_map: torch.Tensor,          # (T, K) long, -1 or ≥0
        objectness: Optional[torch.Tensor] = None,  # (T, K) in [0,1], 1=clean object, ~0=fragment
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Aggregate per-object features using object_index_map.

        Returns:
            id_protos  : (M, D_s)
            obj_feats  : (T, M, D_g)
            obj_mask   : (T, M)
            importance : (M,)
            M          : int, number of unique objects (may exceed K)
        """
        T, K, D_s = slots.shape
        D_g = state_feats.shape[-1]
        device = slots.device
        dtype = slots.dtype

        # Find all unique object IDs (exclude -1)
        unique_ids = obj_map[obj_map >= 0].unique()
        U = unique_ids.numel()

        if U == 0:
            # Fallback: single object from most-visible slot
            best_k = p_visible.sum(0).argmax().item()
            return (
                slots[:, best_k].mean(0, keepdim=True),
                state_feats[:, best_k].unsqueeze(1),
                torch.ones(T, 1, device=device, dtype=dtype),
                torch.tensor([float(T)], device=device, dtype=dtype),
                1,
            )

        # Allocate per-object buffers
        id_protos = torch.zeros(U, D_s, device=device, dtype=dtype)
        obj_feats = torch.zeros(T, U, D_g, device=device, dtype=dtype)
        obj_mask = torch.zeros(T, U, device=device, dtype=dtype)
        importance = torch.zeros(U, device=device, dtype=dtype)

        # Build a uid → local_index mapping
        uid_to_idx = {}
        for i, uid in enumerate(unique_ids.tolist()):
            uid_to_idx[int(uid)] = i

        # Scatter: for each (t, k) with a valid object ID, accumulate
        weight_sum = torch.zeros(U, device=device, dtype=dtype)
        # Per-(t, object) weight accumulator for state-feature aggregation.
        # With cross-slot instance ids, two slots legitimately sharing one oid
        # in the SAME frame is real and common; the old `obj_feats[t,idx] = ...`
        # overwrite kept an arbitrary one of them (whichever k came last). We
        # aggregate by the same visibility×objectness weight instead, so the
        # cleaner / more visible slot dominates the per-frame state feature.
        feat_wsum = torch.zeros(T, U, device=device, dtype=dtype)
        # Per-object objectness accumulation (mean over its visible frames),
        # used to down-rank fragment-dominated objects in the top-M prune.
        objn_sum = torch.zeros(U, device=device, dtype=dtype)
        objn_cnt = torch.zeros(U, device=device, dtype=dtype)

        for t in range(T):
            for k in range(K):
                uid = obj_map[t, k].item()
                if uid < 0:
                    continue
                idx = uid_to_idx[uid]
                w = p_visible[t, k].item()

                # Fragment gating: scale the per-frame contribution by an
                # objectness score (1=clean object, ~0=scattered fragment),
                # floored so a clean object never gets fully zeroed by one
                # noisy frame. This keeps fragment frames from polluting the
                # identity prototype.
                if objectness is not None:
                    o = objectness[t, k].item()
                    o = max(o, self.frag_weight_floor)
                    w = w * o
                    objn_sum[idx] += objectness[t, k].item()
                    objn_cnt[idx] += 1.0

                # Identity prototype: visibility-weighted accumulation
                id_protos[idx] += slots[t, k] * w
                weight_sum[idx] += w

                # State features: weighted accumulation over all slots mapped
                # to this object at this frame (normalized below).
                obj_feats[t, idx] += state_feats[t, k] * w
                feat_wsum[t, idx] += w
                obj_mask[t, idx] = 1.0

        # Normalize prototypes
        weight_sum = weight_sum.clamp(min=1e-8)
        id_protos = id_protos / weight_sum.unsqueeze(-1)

        # Normalize per-frame state features (positions with mask=0 stay zero).
        obj_feats = obj_feats / feat_wsum.clamp(min=1e-8).unsqueeze(-1)

        # Importance: visible frame count + state change magnitude
        vis_counts = obj_mask.sum(dim=0)  # (U,)
        importance = vis_counts.clone()

        if T > 1:
            delta = torch.norm(
                obj_feats[1:, :, :self.traj_dim] - obj_feats[:-1, :, :self.traj_dim],
                dim=-1)
            pair = obj_mask[1:] * obj_mask[:-1]
            d_sum = (delta * pair).sum(0)
            d_cnt = pair.sum(0).clamp(min=1.0)
            importance = importance + 0.5 * (d_sum / d_cnt)

        # Fragment down-ranking: multiply importance by each object's mean
        # objectness. A consistently scattered object (low mean objectness)
        # is pushed toward the bottom of the top-M prune, so the LLM's object
        # list is dominated by clean foreground objects rather than texture
        # tiles. Floored so a borderline object is de-prioritized, not erased.
        if objectness is not None:
            obj_objn = objn_sum / objn_cnt.clamp(min=1.0)        # (U,)
            obj_objn = obj_objn.clamp(min=self.frag_weight_floor)
            importance = importance * obj_objn

        # Keep top max_objects
        M = min(U, self.max_objects)
        if U > self.max_objects:
            top = importance.argsort(descending=True)[:M]
            id_protos = id_protos[top]
            obj_feats = obj_feats[:, top]
            obj_mask = obj_mask[:, top]
            importance = importance[top]

        return id_protos, obj_feats, obj_mask, importance, M

    # NOTE: diagnostic only. Pass the SAME identity-source features used in
    # training (pooled appearance under Plan A) as the first argument, or the
    # reported prototypes/importance will not match the training-time inventory.
    def build_inventory_meta(
        self,
        slots: torch.Tensor,
        state_feats: torch.Tensor,
        p_visible: torch.Tensor,
        obj_map: torch.Tensor,
    ) -> Dict:
        """
        Build clip inventory S and return slot↔object membership for debugging.

        Returns:
            dict with keys:
              - M, U: final / raw object counts
              - unique_uids: all clip-level object IDs before top-M prune
              - kept_uids: object IDs that enter final inventory S
              - dropped_uids: pruned object IDs (when U > max_objects)
              - importance: (U,) tensor aligned with unique_uids
              - membership: list[dict] per uid with slot_indices, n_assignments,
                last_slot (slot k at final visible frame)
              - id_protos, obj_mask, obj_feats: same as _build_inventory
        """
        T, K, _ = slots.shape
        device = slots.device

        unique_ids = obj_map[obj_map >= 0].unique()
        U = int(unique_ids.numel())

        membership: List[Dict] = []
        if U == 0:
            best_k = int(p_visible.sum(0).argmax().item())
            id_protos, obj_feats, obj_mask, importance, M = self._build_inventory(
                slots, state_feats, p_visible, obj_map,
            )
            return {
                "M": M, "U": 0,
                "unique_uids": [],
                "kept_uids": [0],
                "dropped_uids": [],
                "importance": importance,
                "membership": [{
                    "uid": 0,
                    "slot_indices": [best_k],
                    "n_assignments": int(T),
                    "last_slot": best_k,
                    "visible_frames": int(T),
                }],
                "id_protos": id_protos,
                "obj_mask": obj_mask,
                "obj_feats": obj_feats,
            }

        uid_to_idx = {int(u): i for i, u in enumerate(unique_ids.tolist())}
        slot_sets = [set() for _ in range(U)]
        assign_counts = torch.zeros(U, device=device)
        last_slot = [-1] * U
        last_t = [-1] * U

        for t in range(T):
            for k in range(K):
                uid = int(obj_map[t, k].item())
                if uid < 0:
                    continue
                idx = uid_to_idx[uid]
                slot_sets[idx].add(k)
                assign_counts[idx] += 1
                if p_visible[t, k] > self.visibility_threshold:
                    last_slot[idx] = k
                    last_t[idx] = t

        id_protos, obj_feats, obj_mask, importance, M = self._build_inventory(
            slots, state_feats, p_visible, obj_map,
        )

        if U > self.max_objects:
            top = importance.argsort(descending=True)[: self.max_objects]
            kept_idx = top.tolist()
            dropped_idx = [i for i in range(U) if i not in set(kept_idx)]
        else:
            kept_idx = list(range(U))
            dropped_idx = []

        uid_list = [int(unique_ids[i]) for i in range(U)]
        kept_uids = [uid_list[i] for i in kept_idx]
        dropped_uids = [uid_list[i] for i in dropped_idx]

        for i, uid in enumerate(uid_list):
            vis_frames = int(obj_mask[:, i].sum().item()) if i < obj_mask.shape[1] else 0
            membership.append({
                "uid": uid,
                "slot_indices": sorted(slot_sets[i]),
                "n_assignments": int(assign_counts[i].item()),
                "last_slot": last_slot[i],
                "last_visible_t": last_t[i],
                "visible_frames": vis_frames,
                "in_final_S": i in kept_idx,
                "importance": float(importance[i].item()) if i < importance.numel() else 0.0,
            })

        return {
            "M": M,
            "U": U,
            "unique_uids": uid_list,
            "kept_uids": kept_uids,
            "dropped_uids": dropped_uids,
            "importance": importance,
            "membership": membership,
            "id_protos": id_protos,
            "obj_mask": obj_mask,
            "obj_feats": obj_feats,
        }

    # ------------------------------------------------------------------ #
    #  Segmentation
    # ------------------------------------------------------------------ #

    def _uniform_segments(self, T: int) -> List[Tuple[int, int]]:
        if T <= 0:
            return [(0, 1)] * self.num_segments
        bnd = torch.linspace(0, T, self.num_segments + 1).round().long().tolist()
        segs = [(bnd[i], max(bnd[i+1], bnd[i]+1)) for i in range(self.num_segments)]
        segs[-1] = (segs[-1][0], T)
        return segs

    def _importance_segments(self, states, p_visible, event_flags):
        T, J = states.shape[0], self.num_segments
        if J <= 1 or T <= 1:
            return [(0, T)]

        vis_bin = (p_visible > self.visibility_threshold).float()
        vis_ch = torch.zeros_like(vis_bin)
        vis_ch[1:] = torch.abs(vis_bin[1:] - vis_bin[:-1])
        reid = event_flags[..., 0] if self.event_dim >= 1 else torch.zeros_like(vis_bin)
        s_ch = torch.zeros(T, states.shape[1], device=states.device, dtype=states.dtype)
        if T > 1:
            s_ch[1:] = torch.norm(states[1:] - states[:-1], dim=-1)

        imp = (self.w_reid * reid.sum(1)
               + self.w_visible_change * vis_ch.sum(1)
               + self.w_state_change * s_ch.mean(1))

        if self.importance_protect_radius > 0:
            ks = 2 * self.importance_protect_radius + 1
            imp_s = F.max_pool1d(imp[None, None], ks, 1,
                                 self.importance_protect_radius)[0, 0]
        else:
            imp_s = imp

        boundaries = [0]
        for i in range(1, J):
            tgt = round(i * T / J)
            lo = max(boundaries[-1] + self.min_segment_len,
                     tgt - self.importance_search_radius)
            hi = min(T - (J - i) * self.min_segment_len,
                     tgt + self.importance_search_radius)
            if lo > hi:
                b = max(boundaries[-1] + self.min_segment_len, min(tgt, T-1))
            else:
                cands = torch.arange(lo, hi+1, device=imp.device)
                costs = torch.maximum(imp_s[(cands-1).clamp(0, T-1)],
                                      imp_s[cands.clamp(0, T-1)])
                b = int(cands[costs.argmin()].item())
            boundaries.append(b)
        boundaries.append(T)

        segs = [(boundaries[i], max(boundaries[i+1], boundaries[i]+1))
                for i in range(J)]
        segs[-1] = (segs[-1][0], T)
        return segs

    def _select_segments(self, states, p_visible, event_flags):
        if self.segmentation_strategy == "importance":
            return self._importance_segments(states, p_visible, event_flags)
        return self._uniform_segments(states.shape[0])

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        slots_seq: torch.Tensor,
        states_seq: torch.Tensor,
        observations_seq: torch.Tensor,
        p_visible_seq: Optional[torch.Tensor] = None,
        event_flags_seq: Optional[torch.Tensor] = None,
        object_index_map: Optional[torch.Tensor] = None,
        appearance_seq: Optional[torch.Tensor] = None,  # (B, T, K, appearance_dim) pooled SigLIP
    ) -> Dict[str, torch.Tensor]:
        B, T, K, _ = slots_seq.shape
        device = slots_seq.device
        dtype = slots_seq.dtype
        M = self.max_objects
        J = self.num_segments

        needs_appearance = (self.identity_source == "pooled_patch"
                            or self.use_state_appearance)
        if needs_appearance:
            assert appearance_seq is not None, (
                "identity_source='pooled_patch' / use_state_appearance=True "
                "require appearance_seq (attention-pooled SigLIP features).")
            assert appearance_seq.shape[-1] == self.appearance_dim, (
                f"appearance_seq dim {appearance_seq.shape[-1]} != "
                f"configured appearance_dim {self.appearance_dim}")
            appearance_seq = appearance_seq.to(dtype=dtype)

        if p_visible_seq is None:
            p_visible_seq = torch.ones(B, T, K, device=device, dtype=dtype)
        if event_flags_seq is None:
            event_flags_seq = torch.zeros(B, T, K, self.event_dim,
                                          device=device, dtype=dtype)
        if object_index_map is None:
            # Fallback: slot index = object ID (old behaviour, M ≤ K)
            vis = (p_visible_seq > self.visibility_threshold)
            object_index_map = torch.arange(K, device=device).expand(B, T, K).clone()
            object_index_map[~vis] = -1

        state_parts = [
            states_seq, observations_seq,
            p_visible_seq.unsqueeze(-1), event_flags_seq,
        ]
        if self.use_state_appearance:
            # Append the per-frame pooled appearance so segment tokens carry
            # actual visual content (color/texture/semantics), not just
            # geometry statistics.
            state_parts.append(appearance_seq)
        state_feats = torch.cat(state_parts, dim=-1)

        # Identity source (Plan A): the slot-content probe showed appearance
        # is invisible to slot-vector cosine and is diluted by cross-slot
        # averaging of near-orthogonal vectors. The pooled SigLIP feature IS
        # the appearance, so aggregate identity prototypes from it directly.
        identity_feats = (appearance_seq if self.identity_source == "pooled_patch"
                          else slots_seq)

        # Objectness for fragment filtering: mass × (1 - entropy), the same
        # reliability signal used by Stage-2 traj_pred. A scattered fragment
        # has low mass and/or high entropy → low objectness. "peak" mode uses
        # the max-attention concentration instead. "none" disables filtering.
        objectness_seq = self._compute_objectness(observations_seq)  # (B,T,K) or None

        id_tokens = torch.zeros(B, M, self.llm_dim, device=device, dtype=dtype)
        st_tokens = torch.zeros(B, J, M, self.llm_dim, device=device, dtype=dtype)
        id_mask = torch.zeros(B, M, device=device, dtype=dtype)
        st_mask = torch.zeros(B, J, M, device=device, dtype=dtype)
        seg_out = torch.zeros(B, J, 2, device=device, dtype=torch.long)

        for b in range(B):
            segs = self._select_segments(
                states_seq[b], p_visible_seq[b], event_flags_seq[b])
            for j, (s, e) in enumerate(segs):
                seg_out[b, j, 0] = s
                seg_out[b, j, 1] = e

            id_protos, obj_feats, obj_mask, importance, n_valid = \
                self._build_inventory(
                    identity_feats[b], state_feats[b], p_visible_seq[b],
                    object_index_map[b],
                    objectness=objectness_seq[b] if objectness_seq is not None else None)

            if n_valid > 0:
                normed = self.id_norm(id_protos)
                id_proj = self.project_id(normed)
                id_proj = id_proj + self.type_embed_id[0, 0]
                id_proj = id_proj + self.object_embed[0, :n_valid]
                id_tokens[b, :n_valid] = id_proj.to(dtype=dtype)
                id_mask[b, :n_valid] = 1.0

            for j, (s, e) in enumerate(segs):
                if n_valid == 0:
                    continue
                seg_m = obj_mask[s:e]
                seg_f = obj_feats[s:e]
                denom = seg_m.sum(dim=0)
                has = denom >= 0.5

                if not has.any():
                    continue

                pooled = (seg_f * seg_m.unsqueeze(-1)).sum(0)
                pooled = pooled / denom.clamp(min=1.0).unsqueeze(-1)

                valid_m = torch.where(has)[0]
                feat = pooled[valid_m]                          # (n, state_input_dim)
                if self.decouple_state_appearance:
                    # Separate norm+projection per block so the 1152-d appearance
                    # does not drown the 92-d geometry; sum keeps token count.
                    geom = feat[..., :self.geom_dim]
                    st_proj = self.project_state_geom(self.state_norm_geom(geom))
                    if self.use_state_appearance:
                        appear = feat[..., self.geom_dim:]
                        st_proj = st_proj + self.project_state_appear(
                            self.state_norm_appear(appear))
                else:
                    st_proj = self.project_state(self.state_norm(feat))
                st_proj = (st_proj
                           + self.type_embed_state[0, 0]
                           + self.object_embed[0, valid_m]
                           + self.segment_embed[0, j, 0])
                if self.spatial_pos_token:
                    centroid = feat[..., self.centroid_offset:self.centroid_offset + 2]
                    st_proj = st_proj + self.spatial_embed(centroid)
                st_tokens[b, j, valid_m] = st_proj.to(dtype=dtype)
                st_mask[b, j, valid_m] = 1.0

        flat_st = st_tokens.reshape(B, J * M, self.llm_dim)
        flat_st_mask = st_mask.reshape(B, J * M)
        object_tokens = torch.cat([id_tokens, flat_st], dim=1)
        token_mask = torch.cat([id_mask, flat_st_mask], dim=1)

        return {
            "object_tokens": object_tokens,
            "token_mask": token_mask,
            "identity_tokens": id_tokens,
            "state_tokens": st_tokens,
            "id_mask": id_mask,
            "state_mask": st_mask,
            "segments": seg_out,
        }


def build_typed_token_projector(config: Dict) -> TypedObjectTokenProjector:
    return TypedObjectTokenProjector(
        slot_dim=config.get("slot_dim", 64),
        traj_dim=config.get("traj_dim", 64),
        obs_dim=config.get("obs_dim", 25),
        event_dim=config.get("event_dim", 2),
        llm_dim=config.get("llm_dim", 3584),
        proj_hidden_dim=config.get("proj_hidden_dim", None),
        num_proj_layers=config.get("num_proj_layers", 2),
        max_objects=config.get("max_objects", 11),
        num_segments=config.get("num_segments", 4),
        visibility_threshold=config.get("visibility_threshold", 0.5),
        segmentation_strategy=config.get("segmentation_strategy", "uniform"),
        importance_protect_radius=config.get("importance_protect_radius", 4),
        importance_search_radius=config.get("importance_search_radius", 6),
        min_segment_len=config.get("min_segment_len", 2),
        w_reid=config.get("w_reid", 1.0),
        w_visible_change=config.get("w_visible_change", 0.75),
        w_state_change=config.get("w_state_change", 0.5),
        frag_filter_mode=config.get("frag_filter_mode", "mass_entropy"),
        frag_weight_floor=config.get("frag_weight_floor", 0.1),
        identity_source=config.get("identity_source", "pooled_patch"),
        appearance_dim=config.get("appearance_dim", config.get("patch_feat_dim", 1152)),
        use_state_appearance=config.get("use_state_appearance", True),
        decouple_state_appearance=config.get("decouple_state_appearance", False),
        spatial_pos_token=config.get("spatial_pos_token", False),
    )

# =============================================================================
#  Patch bypass projector  (dual-channel: object tokens + patch tokens)
# =============================================================================

class PatchTokenProjector(nn.Module):
    """SigLIP patch features → a small set of patch tokens for the LLM.

    Motivation: the object channel compresses 729 patches/frame into ~144
    object tokens and the LLM never sees patch-level pixels — which caps
    fine-grained grounding (Color / Spatial / Object / Number). This bypass
    gives the LLM a direct, spatially-resolved view by sampling a few frames
    and pooling each to a small spatial grid, with learned spatial + frame
    position embeddings so the LLM knows WHERE / WHEN each token comes from.

    Default config: 4 frames × 4×4 grid = 64 patch tokens (space-leaning),
    targeting ActivityNet's weakest, spatially fine-grained question types.
    """

    def __init__(
        self,
        patch_feat_dim: int = 1152,      # raw SigLIP hidden size
        llm_dim: int = 3584,
        num_frames_sample: int = 4,      # frames uniformly sampled from T
        grid_size: int = 4,              # G: each sampled frame pooled to G×G
        proj_hidden_dim: Optional[int] = None,
        num_proj_layers: int = 2,
    ):
        super().__init__()
        self.patch_feat_dim = patch_feat_dim
        self.llm_dim = llm_dim
        self.num_frames_sample = num_frames_sample
        self.grid_size = grid_size
        self.num_patch_tokens = num_frames_sample * grid_size * grid_size

        if proj_hidden_dim is None:
            proj_hidden_dim = llm_dim

        # Projection MLP: SigLIP dim → LLM dim
        if num_proj_layers == 1:
            self.project = nn.Linear(patch_feat_dim, llm_dim)
        else:
            layers = [nn.Linear(patch_feat_dim, proj_hidden_dim), nn.GELU()]
            for _ in range(num_proj_layers - 2):
                layers += [nn.Linear(proj_hidden_dim, proj_hidden_dim), nn.GELU()]
            layers.append(nn.Linear(proj_hidden_dim, llm_dim))
            self.project = nn.Sequential(*layers)

        self.in_norm = nn.LayerNorm(patch_feat_dim)

        # Learned position embeddings: spatial (G×G) + frame index, plus a
        # type embedding distinguishing patch tokens from object tokens.
        self.spatial_pos_embed = nn.Parameter(
            torch.zeros(1, grid_size * grid_size, llm_dim))
        self.frame_pos_embed = nn.Parameter(
            torch.zeros(1, num_frames_sample, llm_dim))
        self.type_embed = nn.Parameter(torch.zeros(1, 1, llm_dim))
        nn.init.normal_(self.spatial_pos_embed, std=0.02)
        nn.init.normal_(self.frame_pos_embed, std=0.02)
        nn.init.normal_(self.type_embed, std=0.02)

    def forward(self, vision_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            vision_features: (B, T, N, D_v) raw SigLIP patch features.
                N must be a perfect square (e.g. 729 = 27×27).
        Returns:
            patch_tokens: (B, num_patch_tokens, llm_dim)
            patch_mask:   (B, num_patch_tokens)  all ones
        """
        B, T, N, D_v = vision_features.shape
        device = vision_features.device
        dtype = self.project[0].weight.dtype if isinstance(self.project, nn.Sequential) \
            else self.project.weight.dtype

        side = int(round(math.sqrt(N)))
        assert side * side == N, f"N={N} is not a perfect square; cannot grid-pool."

        # 1) Uniformly sample frames along T
        n_f = min(self.num_frames_sample, T)
        idx = torch.linspace(0, T - 1, n_f, device=device).round().long()
        feats = vision_features.index_select(1, idx)          # (B, n_f, N, D_v)

        # 2) Spatial grid pool: (N=side×side) → grid_size×grid_size
        feats = feats.reshape(B * n_f, side, side, D_v).permute(0, 3, 1, 2)  # (B*n_f, D_v, side, side)
        feats = F.adaptive_avg_pool2d(feats, (self.grid_size, self.grid_size))  # (B*n_f, D_v, G, G)
        G2 = self.grid_size * self.grid_size
        feats = feats.flatten(2).transpose(1, 2)              # (B*n_f, G2, D_v)
        feats = feats.reshape(B, n_f, G2, D_v)                # (B, n_f, G2, D_v)

        # 3) Project to LLM dim
        feats = self.in_norm(feats.to(dtype))
        tokens = self.project(feats)                          # (B, n_f, G2, llm_dim)

        # 4) Add spatial + frame position embeddings
        tokens = tokens + self.spatial_pos_embed.unsqueeze(1)      # broadcast over frames
        tokens = tokens + self.frame_pos_embed[:, :n_f].unsqueeze(2)  # broadcast over grid
        tokens = tokens + self.type_embed.unsqueeze(1)

        # 5) Flatten to a token sequence
        tokens = tokens.reshape(B, n_f * G2, self.llm_dim)
        mask = torch.ones(B, n_f * G2, device=device, dtype=tokens.dtype)
        return {"patch_tokens": tokens, "patch_mask": mask}


def build_patch_token_projector(config: Dict) -> PatchTokenProjector:
    return PatchTokenProjector(
        patch_feat_dim=config.get("patch_feat_dim", 1152),
        llm_dim=config.get("llm_dim", 3584),
        num_frames_sample=config.get("patch_num_frames", 4),
        grid_size=config.get("patch_grid_size", 4),
        proj_hidden_dim=config.get("proj_hidden_dim", None),
        num_proj_layers=config.get("num_proj_layers", 2),
    )