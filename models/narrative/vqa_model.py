"""
SlotNarrative Stage 3: Video QA Model.

Architecture:
    Video → [Frozen Stage 2 Encoder] → full object-centric sequences
          → [Build object_index_map from Memory Bank signals]
          → [Clip-level inventory + typed projector] → ID tokens + segmented state tokens
          → [LLM with LoRA] → answer

Key insight: Memory Bank Phase B already decides at each frame whether a
reappeared slot is an old object (reid_event=1) or a genuinely new object
(new_object_event=1).  We piggyback on these decisions to build a clip-level
object index map without any additional cosine matching.
"""

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.slot_video_encoder import build_slot_video_encoder
from models.narrative.observation_extractor import ObjectObservationExtractor
from models.narrative.trajectory_encoder import TrajectoryEncoder
from models.narrative.presence_estimator import AttentionStatistics, PresenceEstimator
from models.narrative.memory_bank import PresenceGatedStateHold, ObjectMemoryBank
from models.narrative.typed_token_projector import TypedObjectTokenProjector, PatchTokenProjector


class SlotNarrativeVQAModel(nn.Module):
    """Frozen Stage 1+2 encoder + trainable Stage 3 typed token projector."""

    def __init__(
        self,
        stage2_config: Dict[str, Any],
        projector_config: Dict[str, Any],
    ):
        super().__init__()

        model_cfg = stage2_config.get("model", stage2_config)
        self.visual_encoder = build_slot_video_encoder(model_cfg)
        self.spatial_size = self.visual_encoder.spatial_size
        self.slot_dim = self.visual_encoder.slot_dim

        obs_cfg = stage2_config.get("observation", {})
        self.obs_extractor = ObjectObservationExtractor(
            spatial_size=self.spatial_size,
            enable_motion=obs_cfg.get("enable_motion", True),
            enable_morphology=obs_cfg.get("enable_morphology", True),
            clamp_kurtosis=obs_cfg.get("clamp_kurtosis", 6.0),
        )

        traj_cfg = stage2_config.get("trajectory_encoder", {})
        traj_output_dim = traj_cfg.get("output_dim", 64)
        self.trajectory_encoder = TrajectoryEncoder(
            input_dim=traj_cfg.get("input_dim", self.obs_extractor.output_dim),
            hidden_dim=traj_cfg.get("hidden_dim", 128),
            output_dim=traj_output_dim,
            kernel_size=traj_cfg.get("kernel_size", 5),
            num_layers=traj_cfg.get("num_layers", 3),
        )

        pres_cfg = stage2_config.get("presence", {})
        self.use_presence = pres_cfg.get("enable", False)
        if self.use_presence:
            self.presence_estimator = PresenceEstimator(
                slot_dim=self.slot_dim,
                attn_stats_dim=12,
                hidden_dim=pres_cfg.get("hidden_dim", 128),
            )
            self.attn_stats = AttentionStatistics(spatial_size=self.spatial_size)

        mem_cfg = stage2_config.get("memory", {})
        self.use_memory = mem_cfg.get("enable", False)
        self.memory_phase = mem_cfg.get("phase", "A")
        if self.use_memory:
            if self.memory_phase == "A":
                self.memory = PresenceGatedStateHold(
                    threshold=mem_cfg.get("visibility_threshold", 0.5),
                )
            else:
                self.memory = ObjectMemoryBank(
                    slot_dim=self.slot_dim,
                    state_dim=traj_output_dim,
                    patch_feat_dim=mem_cfg.get("patch_feat_dim", 1152),
                    obs_dim=self.obs_extractor.output_dim,
                    traj_summary_window=mem_cfg.get("traj_summary_window", 5),
                    ema_momentum=mem_cfg.get("ema_momentum", 0.9),
                    w_identity=mem_cfg.get("w_identity", 0.3),
                    w_position=mem_cfg.get("w_position", 0.2),
                    w_state=mem_cfg.get("w_state", 0.2),
                    w_patch=mem_cfg.get("w_patch", 0.2),
                    w_trajectory=mem_cfg.get("w_trajectory", 0.1),
                    reid_threshold=mem_cfg.get("reid_threshold", 0.3),
                    visibility_threshold=mem_cfg.get("visibility_threshold", 0.5),
                    position_sigma=mem_cfg.get("position_sigma", 0.1),
                    w_identity_cut=mem_cfg.get("w_identity_cut", 0.5),
                    w_patch_cut=mem_cfg.get("w_patch_cut", 0.5),
                )

        self._freeze_visual_encoder()

        self.projector = TypedObjectTokenProjector(
            slot_dim=self.slot_dim,
            traj_dim=traj_output_dim,
            obs_dim=self.obs_extractor.output_dim,
            event_dim=projector_config.get("event_dim", 2),
            llm_dim=projector_config.get("llm_dim", 3584),
            proj_hidden_dim=projector_config.get("proj_hidden_dim", None),
            num_proj_layers=projector_config.get("num_proj_layers", 2),
            max_objects=projector_config.get("max_objects", 11),
            num_segments=projector_config.get("num_segments", 4),
            visibility_threshold=projector_config.get("visibility_threshold", 0.5),
            segmentation_strategy=projector_config.get("segmentation_strategy", "uniform"),
            importance_protect_radius=projector_config.get("importance_protect_radius", 4),
            importance_search_radius=projector_config.get("importance_search_radius", 6),
            min_segment_len=projector_config.get("min_segment_len", 2),
            w_reid=projector_config.get("w_reid", 1.0),
            w_visible_change=projector_config.get("w_visible_change", 0.75),
            w_state_change=projector_config.get("w_state_change", 0.5),
            frag_filter_mode=projector_config.get("frag_filter_mode", "mass_entropy"),
            frag_weight_floor=projector_config.get("frag_weight_floor", 0.1),
            identity_source=projector_config.get("identity_source", "pooled_patch"),
            appearance_dim=projector_config.get(
                "appearance_dim", projector_config.get("patch_feat_dim", 1152)),
            use_state_appearance=projector_config.get("use_state_appearance", True),
            decouple_state_appearance=projector_config.get("decouple_state_appearance", False),
            spatial_pos_token=projector_config.get("spatial_pos_token", False),
        )

        # Optional patch bypass (dual-channel): feeds raw SigLIP patch features
        # directly to the LLM alongside the object tokens, restoring the
        # fine-grained spatial view the object channel compresses away.
        self.use_patch_bypass = projector_config.get("use_patch_bypass", False)
        if self.use_patch_bypass:
            self.patch_projector = PatchTokenProjector(
                patch_feat_dim=projector_config.get("patch_feat_dim", 1152),
                llm_dim=projector_config.get("llm_dim", 3584),
                num_frames_sample=projector_config.get("patch_num_frames", 4),
                grid_size=projector_config.get("patch_grid_size", 4),
                proj_hidden_dim=projector_config.get("proj_hidden_dim", None),
                num_proj_layers=projector_config.get("num_proj_layers", 2),
            )
        else:
            self.patch_projector = None

    def _freeze_visual_encoder(self):
        for module in [self.visual_encoder, self.obs_extractor, self.trajectory_encoder]:
            for p in module.parameters():
                p.requires_grad = False
        if self.use_presence:
            for p in self.presence_estimator.parameters():
                p.requires_grad = False
            for p in self.attn_stats.parameters():
                p.requires_grad = False
        if self.use_memory:
            for p in self.memory.parameters():
                p.requires_grad = False

    # ------------------------------------------------------------------ #
    #  Build object_index_map from Memory Bank signals
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build_object_index_map(
        p_visible: torch.Tensor,         # (B, T, K)
        reid_events: torch.Tensor,       # (B, T, K)
        new_object_events: torch.Tensor,  # (B, T, K)
        visibility_threshold: float = 0.5,
    ) -> torch.Tensor:
        """
        Assign a clip-level unique object ID to each (t, k) position.

        Logic (per sample b, per slot k, scanning t=0..T-1):
          - t=0, visible: assign a fresh object ID.
          - still_visible (was visible, still visible): keep same object ID.
          - reid_event=1: slot was re-identified as an old object → restore
            that object's ID.  (Handled implicitly: the re-ID'd slot keeps
            the object ID that was assigned when it first appeared; Memory
            Bank already ensured continuity via persistent_states.)
          - new_object_event=1: reappeared slot that did NOT match any
            stored memory → genuinely new object → assign fresh object ID.
          - disappeared / still_invisible: mark as -1 (no object).

        Returns:
            object_index_map: (B, T, K) long tensor.
                -1 = no object at this position.
                ≥0 = clip-level unique object ID u.
        """
        B, T, K = p_visible.shape
        device = p_visible.device

        obj_map = torch.full((B, T, K), -1, dtype=torch.long, device=device)

        for b in range(B):
            next_uid = 0
            # Per-slot current object ID (-1 = not tracking anything)
            slot_uid = [-1] * K

            for t in range(T):
                for k in range(K):
                    visible_now = p_visible[b, t, k] > visibility_threshold

                    if t == 0:
                        if visible_now:
                            slot_uid[k] = next_uid
                            next_uid += 1
                            obj_map[b, t, k] = slot_uid[k]
                        continue

                    visible_prev = p_visible[b, t - 1, k] > visibility_threshold

                    if visible_now and visible_prev:
                        # still_visible: the same object continues on this slot.
                        # NOTE: cross-cut identity is handled upstream by the
                        # Memory Bank (appearance-dominant re-ID), whose
                        # instance_id_map is the PRIMARY identity source. This
                        # fallback runs only when memory is unavailable, so it
                        # stays simple and does not duplicate cut handling.
                        obj_map[b, t, k] = slot_uid[k]

                    elif visible_now and not visible_prev:
                        # reappeared
                        if new_object_events[b, t, k] > 0.5:
                            # New object: assign fresh ID
                            slot_uid[k] = next_uid
                            next_uid += 1
                        # else: reid_event or no stored_mask case
                        # Either way the slot resumes tracking — if re-ID
                        # matched, slot_uid[k] should ideally be the old
                        # object's ID.  But since re-ID restores the *state*
                        # (not the slot index), and the same slot k just
                        # continues, we keep slot_uid[k] unchanged.
                        # If slot_uid[k] was -1 (never seen before on this
                        # slot), treat as new.
                        if slot_uid[k] < 0:
                            slot_uid[k] = next_uid
                            next_uid += 1
                        obj_map[b, t, k] = slot_uid[k]

                    elif not visible_now and visible_prev:
                        # disappeared: don't assign, but keep slot_uid for
                        # potential future re-appearance
                        pass

                    else:
                        # still_invisible: nothing to do
                        pass

        return obj_map

    # ------------------------------------------------------------------ #
    #  Encode video: run frozen Stage 2 + build inventory signals
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def encode_video(self, frames: torch.Tensor, scene_cut_mask: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        """Return full per-object sequences + object_index_map.

        scene_cut_mask: (B, T-1) bool. Drives the frozen pipeline's scene-aware
        behavior so Stage 3 matches Stage 1/2: (1) the encoder resets recurrent
        slot init at cuts, (2) the memory bank switches to appearance-dominant
        re-ID at cuts, and (3) the clip-level object_index_map does not blindly
        carry an identity across a cut (see _build_object_index_map).
        """
        B, T = frames.shape[:2]

        outputs = self.visual_encoder(
            frames, return_features=True, return_reconstruction=False,
            scene_cut_mask=scene_cut_mask)
        slots = outputs["slots"]
        # IMPORTANT: use patch-normalized attention (sum_n=1) for observation
        # extraction. The pre-norm attention (sum_k=1) is for segmentation only.
        # Falls back to 'attention' for backward compatibility with old encoders.
        attention = outputs.get("attention_normalized", outputs["attention"])
        attention_slot_norm = outputs["attention"]  # sum_k=1, for mass only
        vision_features = outputs.get("vision_features")

        attn_det = attention.detach()
        attn_sc_det = attention_slot_norm.detach()
        if vision_features is not None:
            vision_features = vision_features.detach()

        observations = self.obs_extractor(
            attn_det, vision_features,
            attention_slot_normalized=attn_sc_det,
            scene_cut_mask=scene_cut_mask,
        )
        states = self.trajectory_encoder(
            observations,
            scene_cut_mask=scene_cut_mask,
        )

        K = slots.shape[2]
        p_exist = None
        p_visible = None
        reid_events = torch.zeros(B, T, K, device=slots.device, dtype=slots.dtype)
        new_object_events = torch.zeros_like(reid_events)
        instance_id_map = None  # set by Memory Bank phase B if available

        if self.use_presence:
            spatial_stats = self.attn_stats(
                attn_det,
                attention_slot_normalized=attn_sc_det,
            )
            pres_out = self.presence_estimator(slots, spatial_stats)
            p_exist = pres_out["p_exist"]
            p_visible = pres_out["p_visible"]

            if self.use_memory:
                if self.memory_phase == "A":
                    states = self.memory(states, p_visible)
                else:
                    centroids = self.obs_extractor.get_centroids(observations)
                    mem_out = self.memory(
                        states=states, slots=slots, p_visible=p_visible,
                        p_exist=p_exist, centroids=centroids,
                        observations=observations,
                        attention=attn_det, vision_features=vision_features,
                        scene_cut_mask=scene_cut_mask,
                    )
                    states = mem_out["persistent_states"]
                    reid_events = mem_out.get("reid_events", reid_events)
                    new_object_events = mem_out.get(
                        "new_object_events", new_object_events)
                    instance_id_map = mem_out.get("instance_id_map", None)

        if p_visible is None:
            p_visible = torch.ones(B, T, K, device=slots.device, dtype=slots.dtype)
        if p_exist is None:
            p_exist = torch.ones_like(p_visible)

        # Event flags for state features
        visible_bin = (p_visible > 0.5).to(slots.dtype)
        visible_change = torch.zeros_like(visible_bin)
        if T > 1:
            visible_change[:, 1:] = torch.abs(
                visible_bin[:, 1:] - visible_bin[:, :-1])
        event_flags = torch.stack([reid_events, visible_change], dim=-1)

        # Clip-level object index map.
        # PRIMARY: use the Memory Bank's true cross-slot instance ids. They
        # already resolve disappear→reappear AND cross-cut appearance-dominant
        # re-ID, so one real object keeps ONE id across slots/shots — exactly
        # what the inventory needs. We deliberately do NOT re-derive identity
        # from per-slot lifecycle counters (which inflated one object into many
        # uids) and do NOT run a second, coarser cut-based mint here.
        # FALLBACK: only when memory is unavailable (e.g. phase A / disabled).
        if instance_id_map is not None:
            object_index_map = instance_id_map
        else:
            object_index_map = self._build_object_index_map(
                p_visible, reid_events, new_object_events,
                visibility_threshold=0.5,
            )

        return {
            "slots_seq": slots,
            "states_seq": states,
            "observations_seq": observations,
            "p_visible_seq": p_visible,
            "p_exist_seq": p_exist,
            "event_flags_seq": event_flags,
            "object_index_map": object_index_map,
            "reid_events": reid_events,
            "new_object_events": new_object_events,
            # raw SigLIP patch features (B, T, N, D_v) — feeds the patch bypass
            "vision_features": vision_features,
            # patch-normalized (sum_n=1 per slot) — use for per-slot masks
            "attention_normalized": attn_det,
            # slot-competitive (sum_k=1) — use for multi-slot argmax seg
            "attention_slot": attn_sc_det,
        }

    def get_object_tokens(self, frames: torch.Tensor, scene_cut_mask: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        """Video → visual tokens for the LLM.

        Object channel (always): ~144 typed object tokens.
        Patch channel (optional): ~64 patch tokens from raw SigLIP features.
        When the patch bypass is on, the two are concatenated into a single
        token sequence; the Stage-3 splice logic is agnostic to the length.
        """
        v = self.encode_video(frames, scene_cut_mask=scene_cut_mask)

        # Attention-pooled SigLIP appearance per (b,t,k): the true visual
        # content of whatever each slot tracks. attention_normalized sums to 1
        # over patches, so this is a weighted mean. Detached — same as the rest
        # of the frozen visual stack.
        appearance_seq = None
        if (self.projector.identity_source == "pooled_patch"
                or self.projector.use_state_appearance):
            appearance_seq = torch.einsum(
                "btkn,btnd->btkd",
                v["attention_normalized"], v["vision_features"],
            ).detach()

        obj_out = self.projector(
            slots_seq=v["slots_seq"],
            states_seq=v["states_seq"],
            observations_seq=v["observations_seq"],
            p_visible_seq=v["p_visible_seq"],
            event_flags_seq=v["event_flags_seq"],
            object_index_map=v["object_index_map"],
            appearance_seq=appearance_seq,
        )

        if self.patch_projector is None:
            return obj_out

        patch_out = self.patch_projector(v["vision_features"])
        object_tokens = obj_out["object_tokens"]      # (B, M*(1+J), D)
        object_mask = obj_out["token_mask"]           # (B, M*(1+J))
        patch_tokens = patch_out["patch_tokens"]      # (B, P, D)
        patch_mask = patch_out["patch_mask"]          # (B, P)

        # Concatenate: [object tokens ; patch tokens]
        all_tokens = torch.cat([object_tokens, patch_tokens.to(object_tokens.dtype)], dim=1)
        all_mask = torch.cat([object_mask, patch_mask.to(object_mask.dtype)], dim=1)
        out = dict(obj_out)
        out["object_tokens"] = all_tokens
        out["token_mask"] = all_mask
        out["num_object_tokens"] = object_tokens.shape[1]
        out["num_patch_tokens"] = patch_tokens.shape[1]
        return out
