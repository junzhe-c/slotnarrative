"""
SlotNarrative Stage 2 Unified Training Script (Epoch-Based).

Trains the Stage-2 object state space modules (TrajectoryEncoder,
TrajPredHead, PresenceEstimator, ObjectMemoryBank) on top of a frozen
Stage-1 SA backbone. The SA + Adapter + Predictor + Decoder are loaded
from the Stage-1 checkpoint and kept frozen throughout
(``sa_lr_multiplier=0.0`` in yaml).

Training is epoch-based to match Stage 1. The cosine LR schedule resolves
total steps from ``trainer.estimated_stepping_batches`` at runtime, so it
remains correct under any GPU/batch configuration.

Supports both MOVi (synthetic, with GT masks for ablation) and real video
(no GT, pseudo-label presence). Architecture is fully yaml-driven so the
same script handles every Stage-2 variant.

Usage:
    # Real video (default Stage 2 — train all new modules from scratch)
    python scripts/train_stage2.py \\
        --config configs/stage2_real_video.yaml \\
        --load_from ./outputs/slotnarrative_stage1/checkpoints/best.ckpt \\
        --output_dir ./outputs/stage2_real \\
        --devices 2 --precision bf16-mixed

    # Override max_epochs from CLI
    python scripts/train_stage2.py \\
        --config configs/stage2_real_video.yaml \\
        --load_from ./outputs/slotnarrative_stage1/checkpoints/best.ckpt \\
        --max_epochs 20

    # Resume interrupted training (full state)
    python scripts/train_stage2.py \\
        --config configs/stage2_real_video.yaml \\
        --resume_from ./outputs/stage2_real/checkpoints/last.ckpt

    # MOVi-C ablation
    python scripts/train_stage2.py \\
        --config configs/stage2_step3.yaml \\
        --data_config configs/data/movi_c_stage2.yaml \\
        --load_from ./outputs/slotnarrative_stage1/checkpoints/best.ckpt
"""

import argparse
import os
import sys
import math
import shutil
import logging
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import yaml
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    Callback,
)
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger

from data import datamodules
from data.video_chatgpt_dataset import VideoChatGPTDataModule
from losses import SlotContrastLoss, ReconstructionLoss, PresenceLoss
from models.slot_video_encoder import build_slot_video_encoder
from models.narrative.observation_extractor import ObjectObservationExtractor
from models.narrative.trajectory_encoder import TrajectoryEncoder, TrajPredHead
from models.narrative.presence_estimator import PresenceEstimator
from models.narrative.memory_bank import PresenceGatedStateHold, ObjectMemoryBank
from tqdm import tqdm
from utils.config import Config, load_config
from utils.metrics import VideoARI, VideoIoU


# =============================================================================
# Callbacks
# =============================================================================

class StepProgressBar(Callback):
    def __init__(self):
        super().__init__()
        self.pbar = None
        self.session_start_step = 0
        self.total_steps = 0

    def _resolve_total_steps(self, trainer):
        # max_steps wins if explicitly set; otherwise use PL's estimator,
        # which combines max_epochs × len(train_dataloader) / accum.
        if trainer.max_steps and trainer.max_steps > 0:
            return trainer.max_steps
        try:
            return int(trainer.estimated_stepping_batches)
        except Exception:
            return 0

    def on_train_start(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        self.session_start_step = trainer.global_step
        self.total_steps = self._resolve_total_steps(trainer)
        remaining = self.total_steps - self.session_start_step
        if remaining > 0:
            self.pbar = tqdm(total=remaining, initial=0, desc="Training",
                             unit="step", dynamic_ncols=True, leave=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.pbar is None or not trainer.is_global_zero:
            return
        done = trainer.global_step - self.session_start_step
        increment = done - self.pbar.n
        if increment > 0:
            self.pbar.update(increment)
        self.pbar.set_description(
            f"Epoch {trainer.current_epoch}/{trainer.max_epochs} "
            f"Step {trainer.global_step}/{self.total_steps}"
        )
        metrics = trainer.callback_metrics
        postfix = {}
        loss = metrics.get("train/loss_step") or metrics.get("train/loss")
        if loss is not None:
            postfix["loss"] = f"{loss:.3f}"
        self.pbar.set_postfix(postfix)

    def on_validation_start(self, trainer, pl_module):
        if self.pbar:
            self.pbar.clear()

    def on_validation_end(self, trainer, pl_module):
        if self.pbar:
            self.pbar.refresh()

    def on_train_end(self, trainer, pl_module):
        if self.pbar:
            self.pbar.close()


class TrainingSummaryCallback(Callback):
    def __init__(self, log_every_n_steps: int = 1000):
        super().__init__()
        self.log_every = log_every_n_steps
        self.last_step = -1

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero:
            return
        step = trainer.global_step
        if step > 0 and step % self.log_every == 0 and step != self.last_step:
            self.last_step = step
            m = trainer.callback_metrics
            try:
                total_steps = int(trainer.estimated_stepping_batches)
            except Exception:
                total_steps = trainer.max_steps or 0
            parts = [f"Epoch {trainer.current_epoch:3d}/{trainer.max_epochs} "
                     f"Step {step:6d}/{total_steps}"]
            for key in ['train/loss', 'train/loss_rec', 'train/loss_contrast',
                        'train/loss_traj_pred', 'train/contrast_acc',
                        'train/flow_mag_mean',
                        'train/loss_presence', 'train/loss_presence_pseudo',
                        'train/pseudo_exist_ratio', 'train/pseudo_visible_ratio',
                        'train/reid_events']:
                val = m.get(key)
                if val is not None:
                    short = key.split('/')[-1]
                    v = val.item() if isinstance(val, torch.Tensor) else val
                    parts.append(f"{short}: {v:.4f}")
            logging.info(" | ".join(parts))

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero or trainer.sanity_checking:
            return
        m = trainer.callback_metrics
        parts = [f"Epoch {trainer.current_epoch:3d} Step {trainer.global_step:6d} [val]"]
        for key in ['val/loss', 'val/fg_ari', 'val/mbo',
                     'val/loss_traj_pred', 'val/contrast_acc',
                     'val/exist_f1', 'val/visible_f1',
                     'val/loss_presence', 'val/loss_presence_pseudo',
                     'val/pseudo_exist_ratio', 'val/pseudo_visible_ratio',
                     'val/reid_events']:
            val = m.get(key)
            if val is not None:
                short = key.split('/')[-1]
                v = val.item() if isinstance(val, torch.Tensor) else val
                parts.append(f"{short}: {v:.4f}")
        logging.info(" | ".join(parts))
        logging.info("-" * 70)


# =============================================================================
# LightningModule
# =============================================================================

class Stage2UnifiedModule(pl.LightningModule):
    """
    Unified Stage 2 module: Object State Space Model.

    Supports configurable observation extraction (Step 1-3),
    optional presence estimation and memory bank (Step 4),
    and both MOVi-C (with GT) and real video (pseudo-labels).
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.save_hyperparameters(cfg.to_dict())
        self.cfg = cfg

        # ---- Build SlotVideoEncoder (Stage 1 backbone) ----
        model_cfg = cfg.model
        self.model = build_slot_video_encoder(model_cfg.to_dict())
        self.spatial_size = self.model.spatial_size

        # ---- SA freeze handling ----
        # sa_lr_multiplier=0.0 → fully freeze SA + Adapter + Predictor + Decoder
        # (everything in self.model except the frozen vision_encoder, which is
        # already frozen by vision_encoder.freeze=True in config).
        # We flip requires_grad rather than relying on lr=0, so that:
        #   (1) backward skips SA gradient computation (saves memory / compute)
        #   (2) Adam optimizer never touches SA params (no running-stats drift)
        _sa_mult = cfg.get("optimizer", {}).get("sa_lr_multiplier", 0.1)
        if _sa_mult == 0.0:
            logging.info("sa_lr_multiplier=0.0 → freezing SA backbone "
                         "(Adapter + SlotAttention + Predictor + Decoder)")
            for p in self.model.parameters():
                p.requires_grad_(False)
            self._sa_frozen = True
        else:
            self._sa_frozen = False

        # ---- Object Observation Extractor (unified, 0 params) ----
        obs_cfg = cfg.get("observation", {})
        self.obs_extractor = ObjectObservationExtractor(
            spatial_size=self.spatial_size,
            enable_motion=obs_cfg.get("enable_motion", True),
            enable_morphology=obs_cfg.get("enable_morphology", True),
            clamp_kurtosis=obs_cfg.get("clamp_kurtosis", 6.0),
        )
        obs_dim = self.obs_extractor.output_dim

        # ---- Trajectory Encoder (state transition) ----
        traj_cfg = cfg.get("trajectory_encoder", {})
        self.trajectory_encoder = TrajectoryEncoder(
            input_dim=traj_cfg.get("input_dim", obs_dim),
            hidden_dim=traj_cfg.get("hidden_dim", 128),
            output_dim=traj_cfg.get("output_dim", 64),
            kernel_size=traj_cfg.get("kernel_size", 5),
            num_layers=traj_cfg.get("num_layers", 3),
        )

        # ---- TrajPredHead (proxy task) ----
        traj_pred_cfg = cfg.get("traj_pred_head", {})
        self.traj_pred_head = TrajPredHead(
            traj_dim=traj_cfg.get("output_dim", 64),
            target_dim=traj_cfg.get("input_dim", obs_dim),
            hidden_dim=traj_pred_cfg.get("hidden_dim", 64),
            deltas=tuple(traj_pred_cfg.get("deltas", [1, 3])),
        )

        # ---- Presence Estimator (optional, Step 4) ----
        presence_cfg = cfg.get("presence", {})
        self.enable_presence = presence_cfg.get("enable", False)
        if self.enable_presence:
            self.presence_estimator = PresenceEstimator(
                slot_dim=model_cfg.get("slot_attention", {}).get("slot_dim", 64),
                attn_stats_dim=12,
                hidden_dim=presence_cfg.get("hidden_dim", 128),
            )

        # ---- Memory Bank (optional, Step 4) ----
        memory_cfg = cfg.get("memory", {})
        self.enable_memory = memory_cfg.get("enable", False)
        self.memory_phase = memory_cfg.get("phase", "A")  # "A" or "B"
        if self.enable_memory:
            if self.memory_phase == "A":
                self.memory = PresenceGatedStateHold(
                    threshold=memory_cfg.get("visibility_threshold", 0.5),
                )
            else:
                self.memory = ObjectMemoryBank(
                    slot_dim=model_cfg.get("slot_attention", {}).get("slot_dim", 64),
                    state_dim=traj_cfg.get("output_dim", 64),
                    patch_feat_dim=1152,  # SigLIP output dim
                    obs_dim=obs_dim,
                    traj_summary_window=memory_cfg.get("traj_summary_window", 5),
                    ema_momentum=memory_cfg.get("ema_momentum", 0.9),
                    w_identity=memory_cfg.get("w_identity", 0.3),
                    w_position=memory_cfg.get("w_position", 0.2),
                    w_state=memory_cfg.get("w_state", 0.2),
                    w_patch=memory_cfg.get("w_patch", 0.2),
                    w_trajectory=memory_cfg.get("w_trajectory", 0.1),
                    w_identity_cut=memory_cfg.get("w_identity_cut", 0.5),
                    w_patch_cut=memory_cfg.get("w_patch_cut", 0.5),
                    reid_threshold=memory_cfg.get("reid_threshold", 0.3),
                    visibility_threshold=memory_cfg.get("visibility_threshold", 0.5),
                    position_sigma=memory_cfg.get("position_sigma", 0.1),
                )

        # ---- Losses ----
        loss_cfg = cfg.loss

        # L_contrast
        contrast_cfg = loss_cfg.get("contrast", {})
        self.contrast_weight = contrast_cfg.get("weight", 0.5)
        self.contrast_loss_fn = SlotContrastLoss(
            temperature=contrast_cfg.get("temperature", 0.1),
            batch_contrast=contrast_cfg.get("batch_contrast", True),
            normalize=True,
        )

        # L_rec
        rec_cfg = loss_cfg.get("reconstruction", {})
        self.rec_weight = rec_cfg.get("weight", 1.0)
        self.rec_loss_fn = ReconstructionLoss(
            loss_type=rec_cfg.get("type", "mse"), normalize=False,
        )

        # L_traj_pred
        self.traj_pred_weight = loss_cfg.get("traj_pred", {}).get("weight", 0.5)

        # L_presence (MOVi with GT only)
        presence_loss_cfg = loss_cfg.get("presence", {})
        self.presence_weight = presence_loss_cfg.get("weight", 0.3)
        self.data_has_gt = cfg.get("data_has_gt", True)  # False for real video
        if self.enable_presence and self.data_has_gt:
            self.presence_loss_fn = PresenceLoss(
                min_area_ratio=presence_loss_cfg.get("min_area_ratio", 0.001),
                exist_weight=presence_loss_cfg.get("exist_weight", 1.0),
                visible_weight=presence_loss_cfg.get("visible_weight", 0.5),
                label_smoothing=presence_loss_cfg.get("label_smoothing", 0.05),
                unmatched_weight=presence_loss_cfg.get("unmatched_weight", 0.3),
            )

        # Presence pseudo-label config (for real video)
        # Prefer top-level `presence` section for runtime thresholds; keep
        # backward compatibility with older configs that placed them under
        # `loss.presence`.
        self.pseudo_label_N = self.spatial_size ** 2  # for conf formula
        self.tau_visible = presence_cfg.get(
            "tau_visible", presence_loss_cfg.get("tau_visible", 1.0)
        )
        self.tau_exist = presence_cfg.get(
            "tau_exist", presence_loss_cfg.get("tau_exist", 0.3)
        )

        # ---- Optimizer ----
        # Total step count is resolved at configure_optimizers() time from
        # ``trainer.estimated_stepping_batches`` so the cosine schedule works
        # correctly under epoch-based training with arbitrary GPU/batch settings.
        self.optimizer_cfg = cfg.get("optimizer", {})
        self.scheduler_cfg = cfg.get("scheduler", {})
        self.sa_lr_multiplier = cfg.get("optimizer", {}).get("sa_lr_multiplier", 0.1)

    # ================================================================
    # Forward
    # ================================================================

    def forward(self, frames, scene_cut_mask=None):
        return self.model(
            frames,
            return_features=True,
            return_reconstruction=True,
            scene_cut_mask=scene_cut_mask,
        )

    # ================================================================
    # Training step
    # ================================================================

    def train(self, mode: bool = True):
        """Keep frozen SA backbone in eval() mode even during training."""
        super().train(mode)
        if getattr(self, "_sa_frozen", False) and mode:
            self.model.eval()
        return self

    def training_step(self, batch, batch_idx):
        frames = batch["video"]
        if frames.dim() == 5 and frames.shape[1] == 3 and frames.shape[2] > 3:
            frames = frames.permute(0, 2, 1, 3, 4)
        frames = frames.float()

        # Scene-cut mask resets recurrent slot init across shot boundaries,
        # matching the frozen encoder's Stage-1 training regime. Without it the
        # recurrent state leaks across cuts (out-of-distribution for the encoder).
        scene_cut_mask = batch.get("scene_cut_mask", None)

        # Skip decoder forward when SA is frozen (L_rec contributes no gradient).
        need_rec = not getattr(self, "_sa_frozen", False)
        outputs = self.model(
            frames,
            return_features=True,
            return_reconstruction=need_rec,
            scene_cut_mask=scene_cut_mask,
        )
        total_loss = self._compute_losses(outputs, batch, batch_idx=batch_idx, prefix="train")
        self.log("train/loss", total_loss, prog_bar=True, sync_dist=True, on_step=True, on_epoch=True)
        return total_loss

    # ================================================================
    # Validation step
    # ================================================================

    def on_validation_epoch_start(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def validation_step(self, batch, batch_idx):
        frames = batch["video"]
        if frames.dim() == 5 and frames.shape[1] == 3 and frames.shape[2] > 3:
            frames = frames.permute(0, 2, 1, 3, 4)
        frames = frames.float()
        B, T, C, H, W = frames.shape

        scene_cut_mask = batch.get("scene_cut_mask", None)
        outputs = self.model(
            frames,
            return_features=True,
            return_reconstruction=True,
            scene_cut_mask=scene_cut_mask,
        )
        total_loss = self._compute_losses(outputs, batch, batch_idx=batch_idx, prefix="val")
        self.log("val/loss", total_loss, prog_bar=True, sync_dist=True, on_epoch=True)

        # FG-ARI / mBO (only for MOVi with GT)
        seg_key = 'segmentations' if 'segmentations' in batch else 'segmentation'
        if seg_key in batch:
            attention = outputs['attention']
            pred_masks = self._attention_to_masks(attention, (H, W))
            gt_masks = self._process_gt_masks(batch[seg_key], pred_masks.shape)
            if gt_masks is not None:
                try:
                    ari_m = VideoARI(ignore_background=True, ignore_overlaps=True)
                    mbo_m = VideoIoU(ignore_background=True, ignore_overlaps=True, matching='overlap')
                    ari_m.update(gt_masks, pred_masks)
                    v_ari = ari_m.compute()
                    if not torch.isnan(v_ari):
                        self.log("val/fg_ari", v_ari.to(frames.device), sync_dist=True, on_epoch=True)
                    mbo_m.update(gt_masks, pred_masks)
                    v_mbo = mbo_m.compute()
                    if not torch.isnan(v_mbo):
                        self.log("val/mbo", v_mbo.to(frames.device), sync_dist=True, on_epoch=True)
                except Exception as e:
                    if batch_idx == 0:
                        logging.warning(f"Metric error: {e}")

        # ================================================================
        # State persistence probe (for ±Memory ablation on MOVi-C)
        # ================================================================
        # Measures how well persistent_state stays stable across occlusion.
        # For each GT object that disappears (mass→0) and reappears, compute
        # cosine similarity between its state BEFORE disappearance and state
        # AFTER reappearance. Memory Bank should keep this high by freezing
        # state while occluded; baseline (no memory) should drift.
        if self.data_has_gt and seg_key in batch:
            self._state_persistence_probe(outputs, batch[seg_key], prefix="val")

        return total_loss

    @torch.no_grad()
    def _state_persistence_probe(self, outputs, gt_masks_raw, prefix="val"):
        """
        Detect occlusion events in GT and measure state vector similarity
        between last-visible and first-reappearance frames.

        Only called on MOVi-C validation (requires GT masks).
        Logs: val/state_persist_cos_before_after, val/num_occlusion_events
        """
        try:
            attention_normalized = outputs.get(
                'attention_normalized', outputs['attention']
            ).detach()
            slots = outputs['slots'].detach()
            vision_features = outputs.get('vision_features')
            if vision_features is not None:
                vision_features = vision_features.detach()

            # Recompute the same pipeline as training to get persistent state
            scene_cut_mask = outputs.get("scene_cut_mask")
            observation = self.obs_extractor(
                attention_normalized,
                vision_features,
                scene_cut_mask=scene_cut_mask,
            )
            traj = self.trajectory_encoder(
                observation,
                scene_cut_mask=scene_cut_mask,
            )  # (B, T, K, D)

            # Get persistent state after memory (if enabled)
            if self.enable_presence and self.enable_memory:
                spatial_stats = self.obs_extractor.get_spatial_stats(observation)
                presence_out = self.presence_estimator(slots, spatial_stats)
                p_visible = presence_out['p_visible']
                if self.memory_phase == "A":
                    persistent = self.memory(traj, p_visible)
                else:
                    # Phase B path — skip the probe (not the Phase A ablation target)
                    return
            else:
                persistent = traj

            B, T, K, D = persistent.shape

            # Detect occlusion events from GT: per GT object, find frames where
            # mass drops to 0 then recovers. Match GT objects to slots by
            # dominant attention overlap (same logic as presence_loss).
            gt = self._process_gt_masks(
                gt_masks_raw, (B, T, K, self.spatial_size, self.spatial_size)
            )
            if gt is None:
                return

            # gt: (B, T, K_gt, H, W) binary. Compute per-frame area per GT object.
            # We use a permissive matching: for each GT slot g, pick predicted
            # slot k that has highest mean attention overlap across visible frames.
            gt_flat = gt.float().flatten(-2)  # (B, T, K_gt, N)
            attn = attention_normalized  # (B, T, K, N), sum_n=1

            cos_scores = []
            event_count = 0

            for b in range(B):
                # Per-GT visibility: area > threshold
                area_g = gt_flat[b].sum(dim=-1)  # (T, K_gt)
                vis_g = (area_g > 4).float()  # (T, K_gt), threshold 4 pixels
                K_gt = vis_g.shape[-1]

                # Match GT → slot by mean overlap on visible frames
                attn_b = attn[b]  # (T, K, N)
                for g in range(K_gt):
                    vis_frames = vis_g[:, g].nonzero(as_tuple=True)[0]
                    if len(vis_frames) < 4:
                        continue
                    # Detect occlusion pattern: at least one gap
                    vis_bool = vis_g[:, g].bool()
                    # Find first disappearance: last visible frame before a gap
                    t_before = -1
                    t_after = -1
                    state = "visible"
                    for t in range(T):
                        if state == "visible" and vis_bool[t]:
                            t_before = t
                        elif state == "visible" and not vis_bool[t] and t_before >= 0:
                            state = "occluded"
                        elif state == "occluded" and vis_bool[t]:
                            t_after = t
                            break
                    if t_before < 0 or t_after < 0 or t_after - t_before < 2:
                        continue

                    # Match this GT to a predicted slot
                    gt_flat_g = gt_flat[b, vis_frames, g]  # (n_vis, N)
                    attn_vis = attn_b[vis_frames]  # (n_vis, K, N)
                    # overlap[k] = mean_{t, n} attn_vis[t,k,n] * gt_flat_g[t,n]
                    overlap = (attn_vis * gt_flat_g.unsqueeze(1)).sum(dim=-1).mean(dim=0)
                    k = overlap.argmax().item()

                    # State before vs state after
                    s_before = persistent[b, t_before, k]  # (D,)
                    s_after = persistent[b, t_after, k]  # (D,)
                    cos = F.cosine_similarity(
                        s_before.unsqueeze(0), s_after.unsqueeze(0)
                    ).item()
                    cos_scores.append(cos)
                    event_count += 1

            if event_count > 0:
                mean_cos = sum(cos_scores) / len(cos_scores)
                self.log(
                    f"{prefix}/state_persist_cos",
                    torch.tensor(mean_cos, device=slots.device),
                    sync_dist=True, on_epoch=True,
                )
                self.log(
                    f"{prefix}/num_occlusion_events",
                    torch.tensor(float(event_count), device=slots.device),
                    sync_dist=True, on_epoch=True, reduce_fx="sum",
                )
        except Exception as e:
            logging.warning(f"state_persistence_probe failed: {e}")

    # ================================================================
    # Loss computation
    # ================================================================

    def _compute_losses(self, outputs, batch, batch_idx=None, prefix="train"):
        device = outputs['slots'].device
        slots = outputs['slots']
        attention = outputs['attention']
        total_loss = torch.tensor(0.0, device=device)
        scene_cut_mask = outputs.get(
            'scene_cut_mask', batch.get('scene_cut_mask'),
        )
        contrast_pair_mask = None
        if scene_cut_mask is not None:
            contrast_pair_mask = ~scene_cut_mask.to(
                device=device, dtype=torch.bool,
            )

        log_kw = {"sync_dist": True, "on_epoch": True}
        if prefix == "train":
            log_kw["on_step"] = True

        # L_contrast
        # When SA is frozen, slots have requires_grad=False → loss has no gradient.
        # We still compute and log it for monitoring, but skip adding to total_loss
        # to avoid Lightning complaining about backward on a non-grad scalar.
        contrast_out = self.contrast_loss_fn(
            slots,
            mask=contrast_pair_mask,
        )
        if not getattr(self, "_sa_frozen", False):
            total_loss = total_loss + self.contrast_weight * contrast_out['loss']
        self.log(f"{prefix}/loss_contrast", contrast_out['loss'], **log_kw)
        self.log(f"{prefix}/contrast_acc", contrast_out.get('accuracy', 0.0), **log_kw)

        # L_rec
        if 'reconstruction' in outputs and 'reconstruction_target' in outputs:
            rec_out = self.rec_loss_fn(outputs['reconstruction'], outputs['reconstruction_target'])
            if not getattr(self, "_sa_frozen", False):
                total_loss = total_loss + self.rec_weight * rec_out['loss']
            self.log(f"{prefix}/loss_rec", rec_out['loss'], **log_kw)

        # ================================================================
        # Object State Space Model pipeline
        # ================================================================
        # IMPORTANT: observation extraction expects patch-normalized attention
        # (sum over patches = 1 per slot), which is the correct probabilistic
        # semantics for spatial statistics (centroid/mass/peak/entropy).
        # The 'attention' field is slot-competitive (sum over slots = 1) and
        # is used for segmentation/argmax, NOT for observation.
        # EXCEPTION: "mass" feature is only meaningful under slot-normalization
        # — we pass both so AttentionStatistics can compute mass correctly while
        # using patch-norm for everything else.
        attn_for_obs = outputs.get('attention_normalized', attention)
        attn_detached = attn_for_obs.detach()
        attn_slot_norm_detached = attention.detach()  # slot-normalized (sum_k=1)
        vision_features = outputs.get('vision_features')
        if vision_features is not None:
            vision_features = vision_features.detach()

        # Scene-cut mask (B, T-1): produced by the encoder forward (carried in
        # outputs) or, as a fallback, taken straight from the batch. Drives both
        # the L_traj_pred cross-cut masking and the memory bank's appearance-
        # dominant re-ID at shot boundaries.
        # Step 1: Extract observation
        observation = self.obs_extractor(
            attn_detached, vision_features,
            attention_slot_normalized=attn_slot_norm_detached,
            scene_cut_mask=scene_cut_mask,
        )  # (B, T, K, D_o)

        # Step 2: State transition
        traj = self.trajectory_encoder(
            observation,
            scene_cut_mask=scene_cut_mask,
        )  # (B, T, K, 64)

        # Step 3: L_traj_pred with reliability weighting
        spatial_stats = self.obs_extractor.get_spatial_stats(observation)
        mass = self.obs_extractor.get_mass(observation)            # (B, T, K)
        entropy = self.obs_extractor.get_entropy(observation)      # (B, T, K)
        peak = self.obs_extractor.get_peak(observation)            # (B, T, K)

        traj_pred_out = self.traj_pred_head(
            traj, observation,
            reliability_weights=mass * (1 - entropy),  # area-aware reliability
            scene_cut_mask=scene_cut_mask,             # drop cross-cut prediction pairs
        )
        total_loss = total_loss + self.traj_pred_weight * traj_pred_out['loss']
        self.log(f"{prefix}/loss_traj_pred", traj_pred_out['loss'], **log_kw)
        for delta_name, delta_loss in traj_pred_out['loss_per_delta'].items():
            self.log(f"{prefix}/traj_{delta_name}", delta_loss, **log_kw)

        # Step 4: Presence + Memory (optional)
        if self.enable_presence:
            # Compute presence
            # slots NOT detached: L_presence gradient flows back to SA (same as Stage 1),
            # providing objectness signal. SA is already protected by lr × 0.1.
            # spatial_stats remains detached (derived from detached attention).
            presence_out = self.presence_estimator(slots, spatial_stats.detach())
            p_visible = presence_out['p_visible']

            # L_presence
            seg_key = 'segmentations' if 'segmentations' in batch else 'segmentation'
            if self.data_has_gt and seg_key in batch:
                # Tier 1: GT supervision on MOVi
                presence_loss_out = self.presence_loss_fn(
                    presence_out['logits_exist'],
                    presence_out['logits_visible'],
                    attn_detached,
                    batch[seg_key],
                    self.spatial_size,
                )
                total_loss = total_loss + self.presence_weight * presence_loss_out['loss']
                self.log(f"{prefix}/loss_presence", presence_loss_out['loss'], **log_kw)
                self.log(f"{prefix}/exist_f1", presence_loss_out['exist_f1'], **log_kw)
                self.log(f"{prefix}/visible_f1", presence_loss_out['visible_f1'], **log_kw)
            else:
                # Tier 2: Pseudo-label supervision on real video
                # conf = (1 - entropy) × (peak × N)
                N = self.pseudo_label_N
                conf = (1 - entropy) * (peak * N)
                pseudo_visible = (conf > self.tau_visible).float().detach()
                pseudo_exist = (conf > self.tau_exist).float().detach()

                # DEBUG: log first batch to diagnose pseudo-label issues
                if prefix == "train" and batch_idx is not None and batch_idx < 3:
                    has_norm = 'attention_normalized' in outputs
                    # Object/time diagnostics to complement slot-time mean ratios.
                    # pseudo_* are (B, T, K). We report:
                    # 1) per-video number of slots that ever appear/visible,
                    # 2) visible 0->1 event density as a proxy of reappearance triggers,
                    # 3) confidence tier fractions under (tau_exist, tau_visible).
                    exist_any_per_video = pseudo_exist.amax(dim=1).sum(dim=-1).float()   # (B,)
                    visible_any_per_video = pseudo_visible.amax(dim=1).sum(dim=-1).float()  # (B,)
                    vis_prev = pseudo_visible[:, :-1]
                    vis_now = pseudo_visible[:, 1:]
                    vis_rise_events = ((vis_prev < 0.5) & (vis_now > 0.5)).float()
                    vis_rise_rate = vis_rise_events.mean()
                    conf_high = (conf > self.tau_visible).float().mean()
                    conf_mid = ((conf > self.tau_exist) & (conf <= self.tau_visible)).float().mean()
                    conf_low = (conf <= self.tau_exist).float().mean()
                    logging.info(
                        f"[DEBUG pseudo-label] batch={batch_idx} | "
                        f"has_attn_norm={has_norm} | N={N} | "
                        f"peak: mean={peak.mean():.6f} min={peak.min():.6f} max={peak.max():.6f} | "
                        f"entropy: mean={entropy.mean():.4f} | "
                        f"conf: mean={conf.mean():.4f} min={conf.min():.4f} max={conf.max():.4f} | "
                        f"tau_v={self.tau_visible} tau_e={self.tau_exist} | "
                        f"exist_ratio={pseudo_exist.mean():.4f} visible_ratio={pseudo_visible.mean():.4f} | "
                        f"exist_any/video={exist_any_per_video.mean():.2f} visible_any/video={visible_any_per_video.mean():.2f} | "
                        f"visible_rise_rate={vis_rise_rate:.4f} | "
                        f"conf_tiers(low/mid/high)=({conf_low:.3f}/{conf_mid:.3f}/{conf_high:.3f})"
                    )

                # BCE on pseudo labels for both exist and visible
                loss_exist_pseudo = F.binary_cross_entropy_with_logits(
                    presence_out['logits_exist'],
                    pseudo_exist,
                    reduction='mean',
                )
                loss_visible_pseudo = F.binary_cross_entropy_with_logits(
                    presence_out['logits_visible'],
                    pseudo_visible,
                    reduction='mean',
                )
                loss_presence_pseudo = loss_exist_pseudo + 0.5 * loss_visible_pseudo
                total_loss = total_loss + self.presence_weight * loss_presence_pseudo
                self.log(f"{prefix}/loss_presence_pseudo", loss_presence_pseudo, **log_kw)
                self.log(f"{prefix}/pseudo_exist_ratio", pseudo_exist.mean(), **log_kw)
                self.log(f"{prefix}/pseudo_visible_ratio", pseudo_visible.mean(), **log_kw)

            # Memory bank (no loss contribution — purely for state persistence)
            if self.enable_memory:
                with torch.no_grad():
                    centroids = self.obs_extractor.get_centroids(observation)  # (B, T, K, 2)
                    if self.memory_phase == "A":
                        persistent = self.memory(traj, p_visible)
                    else:
                        mem_out = self.memory(
                            states=traj,
                            slots=slots,
                            p_visible=p_visible,
                            centroids=centroids,
                            p_exist=presence_out.get('p_exist'),
                            observations=observation,
                            attention=attn_detached,
                            vision_features=vision_features,
                            scene_cut_mask=scene_cut_mask,
                        )
                        persistent = mem_out['persistent_states']
                        self.log(f"{prefix}/reid_events", mem_out['reid_events'].sum(), **log_kw)
                        self.log(f"{prefix}/reid_score_mean",
                                 mem_out['reid_scores'][mem_out['reid_events'] > 0].mean()
                                 if mem_out['reid_events'].sum() > 0
                                 else torch.zeros(
                                     (), device=mem_out['reid_scores'].device, dtype=mem_out['reid_scores'].dtype
                                 ), **log_kw)
                        # Re-ID diagnostics: split "candidate trigger" vs "score/threshold".
                        reapp_total = mem_out['reid_reappeared_total']
                        cand_total = mem_out['reid_with_memory_candidates_total']
                        matched_total = mem_out['reid_matched_total']
                        row_cnt = mem_out['reid_row_best_score_count']
                        row_above = mem_out['reid_row_above_threshold_total']
                        row_best_mean = (
                            mem_out['reid_row_best_score_sum'] / row_cnt.clamp(min=1.0)
                        )
                        self.log(f"{prefix}/reid_reappeared_total", reapp_total, **log_kw)
                        self.log(f"{prefix}/reid_with_memory_candidates_total", cand_total, **log_kw)
                        self.log(f"{prefix}/reid_candidate_pairs_total", mem_out['reid_candidate_pairs_total'], **log_kw)
                        self.log(f"{prefix}/reid_matched_total", matched_total, **log_kw)
                        self.log(
                            f"{prefix}/reid_candidate_coverage",
                            cand_total / reapp_total.clamp(min=1.0),
                            **log_kw,
                        )
                        self.log(
                            f"{prefix}/reid_accept_rate_among_candidates",
                            matched_total / cand_total.clamp(min=1.0),
                            **log_kw,
                        )
                        self.log(
                            f"{prefix}/reid_row_above_threshold_rate",
                            row_above / row_cnt.clamp(min=1.0),
                            **log_kw,
                        )
                        self.log(f"{prefix}/reid_row_best_score_mean", row_best_mean, **log_kw)
                        obj_cnt = mem_out['object_ratio_count']
                        self.log(f"{prefix}/object_count_estimated", mem_out['object_count_total'], **log_kw)
                        self.log(
                            f"{prefix}/object_exist_ratio_mean",
                            mem_out['object_exist_ratio_sum'] / obj_cnt.clamp(min=1.0),
                            **log_kw,
                        )
                        self.log(
                            f"{prefix}/object_visible_ratio_mean",
                            mem_out['object_visible_ratio_sum'] / obj_cnt.clamp(min=1.0),
                            **log_kw,
                        )
            else:
                persistent = traj

        # Diagnostics
        with torch.no_grad():
            if self.obs_extractor.enable_motion:
                # Motion stats are at indices 12:18 in observation
                flow_mag = observation[:, 1:, :, 15]  # flow_magnitude
                if flow_mag.numel() > 0:
                    self.log(f"{prefix}/flow_mag_mean", flow_mag.mean(), **log_kw)

            self.log(f"{prefix}/desc_norm", observation.norm(dim=-1).mean(), **log_kw)

        return total_loss

    # ================================================================
    # Helpers
    # ================================================================

    def _attention_to_masks(self, attention, image_size):
        B, T, K, N = attention.shape
        H, W = image_size
        patch_h = int(N ** 0.5)
        attention = attention.reshape(B * T, K, patch_h, patch_h)
        attention = F.interpolate(attention, size=(H, W), mode='bilinear', align_corners=False)
        slot_idx = attention.argmax(dim=1)
        masks = F.one_hot(slot_idx, num_classes=K).permute(0, 3, 1, 2).float()
        return masks.reshape(B, T, K, H, W)

    def _process_gt_masks(self, gt_masks, target_shape):
        B, T, K_pred, H, W = target_shape
        try:
            if gt_masks.dim() == 4:
                gt_h, gt_w = gt_masks.shape[-2], gt_masks.shape[-1]
                if gt_h != H or gt_w != W:
                    gt_masks = F.interpolate(
                        gt_masks.float().unsqueeze(1), size=(T, H, W), mode='nearest'
                    ).squeeze(1).long()
                num_classes = int(gt_masks.max().item()) + 1
                gt_masks = F.one_hot(gt_masks.long(), num_classes=num_classes)
                gt_masks = gt_masks.permute(0, 1, 4, 2, 3).float()
            elif gt_masks.dim() == 5:
                if gt_masks.shape[2] < gt_masks.shape[3] and gt_masks.shape[2] < gt_masks.shape[4]:
                    gt_masks = gt_masks.float()
                elif gt_masks.shape[-1] < gt_masks.shape[-2]:
                    gt_masks = gt_masks.permute(0, 1, 4, 2, 3).float()
                else:
                    gt_masks = gt_masks.float()
                gt_h, gt_w = gt_masks.shape[-2], gt_masks.shape[-1]
                if gt_h != H or gt_w != W:
                    B_gt, T_gt, K_gt = gt_masks.shape[:3]
                    gt_masks = gt_masks.reshape(B_gt * T_gt, K_gt, gt_h, gt_w)
                    gt_masks = F.interpolate(gt_masks, size=(H, W), mode='nearest')
                    gt_masks = gt_masks.reshape(B_gt, T_gt, K_gt, H, W)
            else:
                return None
            return gt_masks
        except Exception:
            return None

    # ================================================================
    # Optimizer
    # ================================================================

    def configure_optimizers(self):
        base_lr = self.optimizer_cfg.get("lr", 4e-4)
        weight_decay = self.optimizer_cfg.get("weight_decay", 0.0)
        betas = tuple(self.optimizer_cfg.get("betas", [0.9, 0.999]))

        new_module_params = set()
        new_modules = [self.trajectory_encoder, self.traj_pred_head]
        if self.enable_presence:
            new_modules.append(self.presence_estimator)
        if self.enable_memory and hasattr(self.memory, 'parameters'):
            new_modules.append(self.memory)
        for module in new_modules:
            for p in module.parameters():
                new_module_params.add(id(p))

        sa_params = []
        new_params = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in new_module_params:
                new_params.append(param)
            else:
                sa_params.append(param)

        param_groups = [
            {"params": new_params, "lr": base_lr, "name": "new_modules"},
        ]
        # Only include SA param group if not frozen (avoids empty group, which
        # PyTorch Adam still allows but triggers warnings and wastes memory).
        if len(sa_params) > 0 and self.sa_lr_multiplier > 0:
            param_groups.insert(0, {
                "params": sa_params,
                "lr": base_lr * self.sa_lr_multiplier,
                "name": "sa_finetune"
            })
            logging.info(f"Optimizer: 2 param groups — "
                         f"SA ({len(sa_params)} tensors, lr×{self.sa_lr_multiplier}), "
                         f"new ({len(new_params)} tensors, lr×1.0)")
        else:
            logging.info(f"Optimizer: SA frozen — only 1 param group "
                         f"(new modules, {len(new_params)} tensors, lr={base_lr})")

        optimizer = torch.optim.Adam(param_groups, betas=betas, weight_decay=weight_decay)

        if not self.scheduler_cfg:
            return optimizer

        # Resolve total steps and warmup from epoch-based config.
        total_steps = self._resolve_total_steps()
        warmup_steps = self._resolve_warmup_steps(total_steps)

        if self.trainer.is_global_zero:
            logging.info(
                f"Scheduler: cosine | total_steps={total_steps} | "
                f"warmup_steps={warmup_steps}"
            )

        sched_name = self.scheduler_cfg.get("name", "cosine").lower()

        if sched_name == "cosine":
            min_lr = self.scheduler_cfg.get("min_lr", 1e-6)
            def lr_lambda(step):
                if step < warmup_steps:
                    return step / max(warmup_steps, 1)
                progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
                progress = min(progress, 1.0)
                return max(min_lr / base_lr, 0.5 * (1 + math.cos(math.pi * progress)))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

        return optimizer

    def _resolve_total_steps(self) -> int:
        """Total optimizer steps for the run, using PL's estimator when possible."""
        try:
            est = int(self.trainer.estimated_stepping_batches)
            if est > 0:
                return est
        except Exception:
            pass
        if self.trainer.max_steps and self.trainer.max_steps > 0:
            return self.trainer.max_steps
        return 1

    def _resolve_warmup_steps(self, total_steps: int) -> int:
        """Resolve warmup window (warmup_epochs preferred, then warmup_steps)."""
        if "warmup_epochs" in self.scheduler_cfg:
            warmup_epochs = float(self.scheduler_cfg.get("warmup_epochs", 1))
            max_epochs = max(int(self.trainer.max_epochs or 1), 1)
            return max(1, int(round(warmup_epochs * total_steps / max_epochs)))
        return int(self.scheduler_cfg.get("warmup_steps", 2000))


# =============================================================================
# Main
# =============================================================================

def setup_logging(output_dir: Path, rank: int = 0):
    if rank != 0:
        return
    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(output_dir / "train.log", mode='a')
    fh.setFormatter(formatter)
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(fh)
    root.addHandler(ch)


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 2 Unified: Object State Space Model")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_config", type=str, default=None, help="MOVi data config (not needed for real video)")
    parser.add_argument("--data_dir", type=str, default="./dataset")
    parser.add_argument("--video_dir", type=str, default=None,
                        help="Override cfg.data.video_dir for real-video training")
    parser.add_argument("--output_dir", type=str, default="./outputs/stage2")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--precision", type=str, default="bf16-mixed")
    parser.add_argument("--strategy", type=str, default="auto")
    parser.add_argument("--max_epochs", type=int, default=None,
                        help="Override trainer.max_epochs from yaml")
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--load_from", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast_dev_run", action="store_true")
    parser.add_argument("--limit_train_batches", type=float, default=1.0)
    parser.add_argument("--limit_val_batches", type=float, default=1.0)
    return parser.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rank = int(os.environ.get("LOCAL_RANK", 0))
    setup_logging(output_dir, rank)

    cfg = load_config(args.config)
    trainer_cfg = cfg.get("trainer", {})
    max_epochs = args.max_epochs or trainer_cfg.get("max_epochs", 30)
    log_every = trainer_cfg.get("log_every_n_steps", 1000)
    check_val_every_n_epoch = trainer_cfg.get("check_val_every_n_epoch", 1)
    grad_clip = trainer_cfg.get("gradient_clip_val", 1.0)
    accum_batches = trainer_cfg.get("accumulate_grad_batches", 1)

    # Data: MOVi (webdataset) or real video
    data_type = cfg.get("data_type", "movi")
    if data_type == "real_video":
        data_cfg = cfg.get("data", {})
        scene_cfg = data_cfg.get("scene_cut", {})
        data_module = VideoChatGPTDataModule(
            video_dir=args.video_dir or data_cfg.get("video_dir", ""),
            num_frames=data_cfg.get("num_frames", 100),
            image_size=data_cfg.get("image_size", 384),
            batch_size=data_cfg.get("batch_size", 2),
            num_workers=data_cfg.get("num_workers", 4),
            val_ratio=data_cfg.get("val_ratio", 0.02),
            normalize_type='siglip',
            horizontal_flip=True,
            prefetch_factor=data_cfg.get("prefetch_factor", 4),
            chunk_size=data_cfg.get("chunk_size", None),  # Stage 2: None → full 100-frame
            # Scene-cut: required so the frozen Stage-1 encoder receives the
            # same cut-aware recurrent reset it was trained with.
            scene_cut_enabled=scene_cfg.get("enable", False),
            scene_cut_method=scene_cfg.get("method", "hsv_bhattacharyya"),
            scene_cut_threshold=scene_cfg.get("threshold", 0.35),
            scene_cut_h_bins=scene_cfg.get("h_bins", 50),
            scene_cut_s_bins=scene_cfg.get("s_bins", 60),
            scene_cut_prefer_same_shot_chunks=scene_cfg.get("prefer_same_shot_chunks", False),
            scene_cut_max_retries=scene_cfg.get("max_retries", 3),
        )
    else:
        assert args.data_config is not None, "MOVi data requires --data_config"
        data_cfg = load_config(args.data_config)
        data_module = datamodules.build(data_cfg, data_dir=args.data_dir)

    # Model
    module = Stage2UnifiedModule(cfg)

    # Load checkpoint
    trainer_ckpt_path = None
    if getattr(module, "_sa_frozen", False) and not args.load_from and not args.resume_from:
        raise ValueError(
            "Stage 2 freezes the Stage-1 backbone, so --load_from must point to "
            "a trained Stage-1 checkpoint (or use --resume_from for a Stage-2 run)."
        )
    if args.load_from and not os.path.exists(args.load_from):
        raise FileNotFoundError(f"Stage-1 checkpoint not found: {args.load_from}")
    if args.load_from:
        if rank == 0:
            logging.info(f"Loading weights from: {args.load_from}")
        ckpt = torch.load(args.load_from, map_location='cpu')
        state_dict = ckpt.get('state_dict', ckpt)

        # Handle num_slots mismatch (e.g., MOVi K=11 → real video K=8)
        # Truncate slot_mu and other slot-shaped parameters to target K
        target_K = module.model.num_slots
        keys_to_fix = []
        for key, param in state_dict.items():
            if 'slot_mu' in key or 'slot_log_sigma' in key:
                if param.shape[1] != target_K:
                    keys_to_fix.append(key)
        for key in keys_to_fix:
            old_shape = state_dict[key].shape
            state_dict[key] = state_dict[key][:, :target_K]
            if rank == 0:
                logging.info(f"  Truncated {key}: {list(old_shape)} → {list(state_dict[key].shape)}")

        missing, unexpected = module.load_state_dict(state_dict, strict=False)
        if rank == 0:
            logging.info(f"  Missing: {len(missing)} keys")
            if len(missing) <= 30:
                for k in sorted(missing):
                    logging.info(f"    [missing] {k}")
            logging.info(f"  Unexpected: {len(unexpected)} keys")

    if args.resume_from:
        trainer_ckpt_path = args.resume_from

    # Info
    if rank == 0:
        logging.info("=" * 70)
        logging.info("Stage 2: Object State Space Model (Epoch-Based)")
        logging.info("=" * 70)
        logging.info(f"Data type: {data_type}")
        logging.info(f"Observation dim: {module.obs_extractor.output_dim}")
        logging.info(f"Presence: {module.enable_presence} | Memory: {module.enable_memory} ({module.memory_phase if module.enable_memory else 'N/A'})")
        logging.info(f"Max epochs: {max_epochs} | Val every {check_val_every_n_epoch} epoch(s)")

        total_p = sum(p.numel() for p in module.parameters())
        train_p = sum(p.numel() for p in module.parameters() if p.requires_grad)
        logging.info(f"Params: {total_p / 1e6:.2f}M total, {train_p / 1e6:.2f}M trainable")
        logging.info("=" * 70)

    # Callbacks
    monitor_key = cfg.get("checkpoint", {}).get(
        "monitor", "val/fg_ari" if data_type == "movi" else "val/loss")
    monitor_mode = cfg.get("checkpoint", {}).get(
        "mode", "max" if data_type == "movi" else "min")
    monitor_short = monitor_key.replace("/", "_")

    callbacks = [
        ModelCheckpoint(
            dirpath=output_dir / "checkpoints",
            filename=f"epoch{{epoch:03d}}-step{{step:06d}}-{monitor_short}{{{monitor_key}:.4f}}",
            save_top_k=1,
            monitor=monitor_key,
            mode=monitor_mode,
            every_n_epochs=check_val_every_n_epoch,
            save_last=True,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval="step"),
        TrainingSummaryCallback(log_every_n_steps=log_every),
        StepProgressBar(),
    ]

    loggers = [
        TensorBoardLogger(save_dir=str(output_dir), name="tensorboard", default_hp_metric=False),
        CSVLogger(save_dir=str(output_dir), name="csv_logs"),
    ]

    strategy = "auto" if args.devices <= 1 else (
        args.strategy if args.strategy != "auto" else "ddp_find_unused_parameters_true"
    )

    trainer = pl.Trainer(
        accelerator=args.accelerator, devices=args.devices, strategy=strategy,
        max_epochs=max_epochs, precision=args.precision,
        default_root_dir=str(output_dir), log_every_n_steps=log_every,
        gradient_clip_val=grad_clip,
        check_val_every_n_epoch=check_val_every_n_epoch,
        accumulate_grad_batches=accum_batches,
        callbacks=callbacks, logger=loggers,
        enable_checkpointing=True, enable_progress_bar=False,
        fast_dev_run=args.fast_dev_run,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        num_sanity_val_steps=2,
    )

    trainer.fit(module, datamodule=data_module, ckpt_path=trainer_ckpt_path)

    # Post-training: copy best ckpt + cleanup intermediates
    if trainer.is_global_zero:
        ckpt_dir = output_dir / "checkpoints"

        logging.info("=" * 70)
        logging.info("Training completed!")

        # Find the ModelCheckpoint callback
        ckpt_cb = None
        for cb in callbacks:
            if isinstance(cb, ModelCheckpoint):
                ckpt_cb = cb
                break

        if ckpt_cb and ckpt_cb.best_model_path and Path(ckpt_cb.best_model_path).exists():
            dst = ckpt_dir / "best.ckpt"
            shutil.copy(ckpt_cb.best_model_path, dst)
            logging.info(f"Best {monitor_key}: {ckpt_cb.best_model_score:.4f} → {dst}")

        # Cleanup: keep only best + last
        keep = {"best.ckpt", "last.ckpt"}
        for ckpt_file in ckpt_dir.glob("epoch*.ckpt"):
            if ckpt_file.name not in keep:
                ckpt_file.unlink()
                logging.info(f"  Removed intermediate: {ckpt_file.name}")

        logging.info("=" * 70)


if __name__ == "__main__":
    main()
