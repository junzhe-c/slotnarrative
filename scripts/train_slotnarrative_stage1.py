"""
SlotNarrative Stage 1 Training Script (Step-Based, 100k-step SRL schedule).

Stage 1: train SA on real video (Video-ChatGPT 100K) with the DINOSAUR +
SlotContrast objective:

    L_stage1 = w_rec * L_recon + w_contrast * L_contrast

    L_recon    — DINOSAUR-style feature reconstruction back to frozen
                 SigLIP-SO400M patch features (Seitzer et al., ICLR 2023).
    L_contrast — Cross-frame slot InfoNCE (Manasyan et al., CVPR 2024),
                 implemented by ``losses/slot_contrast.py``.

Anti-collapse is provided by L_recon; no mass-balance term, no presence
supervision (Stage 1 runs on real video without GT masks).

Training is step-based by default. The recommended 100k-step schedule is:

    0   – 10k  : L_base + L_reg
    10k – 20k  : L_base only
    20k – 60k  : L_base + L_CL
    60k – 100k : L_base + L_CL + scene-aware SlotContrast

Validation can run every fixed number of optimizer steps via
``trainer.val_check_interval``.

Single-yaml workflow (matching scripts/train_stage2.py):
    Data settings are inlined under ``data:`` in the main yaml; no
    ``--data_config`` / ``--data_dir`` flags are required.

Usage:
    # Standard real-video run
    python scripts/train_slotnarrative_stage1.py \\
        --config configs/slotnarrative_stage1.yaml \\
        --output_dir ./outputs/slotnarrative_stage1 \\
        --devices 2 --precision bf16-mixed

    # Override max_epochs from CLI
    python scripts/train_slotnarrative_stage1.py \\
        --config configs/slotnarrative_stage1.yaml \\
        --max_epochs 30

    # Warm-start from a previous checkpoint (weights only, epoch 0)
    python scripts/train_slotnarrative_stage1.py \\
        --config configs/slotnarrative_stage1.yaml \\
        --load_from ./outputs/slot_contrast/checkpoints/best.ckpt

    # Resume interrupted training (full state)
    python scripts/train_slotnarrative_stage1.py \\
        --config configs/slotnarrative_stage1.yaml \\
        --resume_from ./outputs/slotnarrative_stage1/checkpoints/last.ckpt
"""

import argparse
import os
import sys
import math
import shutil
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import yaml
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    Callback,
)
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger

from data import datamodules
from data.video_chatgpt_dataset import VideoChatGPTDataModule
from losses import SlotContrastLoss, ReconstructionLoss, SynergisticRepresentationLoss
from losses.presence_loss import PresenceLoss
from models.slot_video_encoder import build_slot_video_encoder
from models.narrative.presence_estimator import AttentionStatistics, PresenceEstimator
from tqdm import tqdm

from utils.config import Config, load_config


# =============================================================================
# Callbacks (same pattern as train_canonical_deformation.py)
# =============================================================================

class StepProgressBar(Callback):
    """Custom progress bar showing step/total_steps with accurate ETA."""

    def __init__(self):
        super().__init__()
        self.pbar = None
        self.session_start_step = 0
        self.total_steps = 0

    def _resolve_total_steps(self, trainer):
        # max_steps wins if it was explicitly set; otherwise use the value
        # PL infers from max_epochs * len(train_dataloader) // accumulate.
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
            self.pbar = tqdm(
                total=remaining,
                initial=0,
                desc=f"Training",
                unit="step",
                dynamic_ncols=True,
                leave=True,
            )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.pbar is None or not trainer.is_global_zero:
            return
        step = trainer.global_step
        done = step - self.session_start_step
        increment = done - self.pbar.n
        if increment > 0:
            self.pbar.update(increment)
        self.pbar.set_description(
            f"Epoch {trainer.current_epoch}/{trainer.max_epochs} "
            f"Step {step}/{self.total_steps}"
        )

        metrics = trainer.callback_metrics
        postfix = {}
        loss = metrics.get("train/loss_step") or metrics.get("train/loss")
        if loss is not None:
            postfix["loss"] = f"{loss:.3f}"
        lr = trainer.optimizers[0].param_groups[0]["lr"]
        postfix["lr"] = f"{lr:.1e}"
        self.pbar.set_postfix(postfix)

    def on_validation_start(self, trainer, pl_module):
        if self.pbar is not None:
            self.pbar.clear()

    def on_validation_end(self, trainer, pl_module):
        if self.pbar is not None:
            self.pbar.refresh()

    def on_train_end(self, trainer, pl_module):
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None


class MilestoneCheckpoint(Callback):
    """Save immutable, never-overwritten checkpoints at preset training steps.

    Use case: preserve a snapshot of the model **before** a risky loss phase
    (e.g. SlotContrast L_SC, or SRL L_CL) activates, so that if positional
    collapse appears after activation, we can ``--resume_from`` that snapshot
    with a modified config (lower weight / different hyperparams / disabled
    entirely) without losing the prior healthy training.

    Args:
        milestones: list of (name, step) tuples. Each milestone is saved
            **once** when ``trainer.global_step >= step``. ``last.ckpt`` /
            ``best.ckpt`` from the main ModelCheckpoint are untouched.
        dirpath: directory to write milestone ckpts into.
        name_prefix: filename prefix (default ``milestone``).

    Resume behavior:
        On resume, milestones already passed are skipped (deduped by name).
        We check ``trainer.global_step`` once at ``on_train_start``.
    """

    def __init__(self, milestones, dirpath, name_prefix: str = "milestone"):
        super().__init__()
        self.milestones = [(str(n), int(s)) for n, s in milestones]
        self.dirpath = Path(dirpath)
        self.dirpath.mkdir(parents=True, exist_ok=True)
        self.name_prefix = str(name_prefix)
        self.saved = set()
        # On resume, treat any milestone whose ckpt file already exists as done.
        for name, _ in self.milestones:
            if any(self.dirpath.glob(f"{self.name_prefix}_{name}-step*.ckpt")):
                self.saved.add(name)

    def on_train_start(self, trainer, pl_module):
        # Mark any milestone already past as saved (avoid re-saving on resume).
        step = int(trainer.global_step)
        for name, target in self.milestones:
            if step >= target:
                self.saved.add(name)
        if trainer.is_global_zero:
            pending = [
                (n, s) for n, s in self.milestones if n not in self.saved
            ]
            if pending:
                lines = ", ".join(f"{n}@{s}" for n, s in pending)
                logging.info(f"[MilestoneCheckpoint] Pending milestones: {lines}")
            else:
                logging.info("[MilestoneCheckpoint] No pending milestones.")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero:
            return
        step = int(trainer.global_step)
        for name, target in self.milestones:
            if name in self.saved:
                continue
            if step >= target:
                fname = f"{self.name_prefix}_{name}-step{step:06d}.ckpt"
                path = self.dirpath / fname
                try:
                    trainer.save_checkpoint(str(path))
                    self.saved.add(name)
                    logging.info(
                        f"[MilestoneCheckpoint] Saved '{name}' at step {step} "
                        f"-> {path.name}"
                    )
                except Exception as exc:
                    logging.warning(
                        f"[MilestoneCheckpoint] Failed to save '{name}' at "
                        f"step {step}: {exc}"
                    )


class TrainingSummaryCallback(Callback):
    """Log training summaries at step-level intervals."""

    def __init__(self, log_every_n_steps: int = 1000):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self.last_logged_step = -1

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero:
            return
        step = trainer.global_step
        if step > 0 and step % self.log_every_n_steps == 0 and step != self.last_logged_step:
            self.last_logged_step = step
            metrics = trainer.callback_metrics
            try:
                total_steps = int(trainer.estimated_stepping_batches)
            except Exception:
                total_steps = trainer.max_steps or 0
            lr = trainer.optimizers[0].param_groups[0]["lr"]

            parts = [
                f"Epoch {trainer.current_epoch:3d}/{trainer.max_epochs}",
                f"Step {step:6d}/{total_steps}",
            ]
            for key in ['train/loss', 'train/loss_rec', 'train/loss_contrast', 'train/loss_srl',
                        'train/contrast_weight_eff', 'train/srl_weight_eff',
                        'train/contrast_acc', 'train/scene_cut_rate']:
                val = metrics.get(key, None)
                if val is not None:
                    short = key.split('/')[-1]
                    parts.append(f"{short}: {val.item() if isinstance(val, torch.Tensor) else val:.4f}")
            parts.append(f"lr: {lr:.2e}")
            logging.info(" | ".join(parts))

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero or trainer.sanity_checking:
            return
        step = trainer.global_step
        metrics = trainer.callback_metrics
        parts = [f"Epoch {trainer.current_epoch:3d} Step {step:6d} [val]"]
        for key in ['val/loss', 'val/loss_rec', 'val/loss_contrast', 'val/loss_srl',
                    'val/contrast_acc', 'val/scene_cut_rate']:
            val = metrics.get(key, None)
            if val is not None:
                short = key.split('/')[-1]
                parts.append(f"{short}: {val.item() if isinstance(val, torch.Tensor) else val:.4f}")
        logging.info(" | ".join(parts))

        # Slot positional-collapse / fragmentation diagnostics
        # (logged when enabled). Fragmentation metrics are most informative
        # on `obs` (patch-normalized) where mass is always 1, but we still
        # log them for `seg` for completeness.
        for name in ("seg", "obs"):
            diag_keys = [
                (f"val/diag_{name}/median_std", "med_std"),
                (f"val/diag_{name}/positional_ratio", "pos%"),
                (f"val/diag_{name}/dynamic_ratio", "dyn%"),
                (f"val/diag_{name}/mass_conc_median", "conc"),
                (f"val/diag_{name}/spatial_disp_median", "disp"),
                (f"val/diag_{name}/frag_ratio", "frag%"),
            ]
            if name == "seg":
                diag_keys.append((f"val/diag_{name}/dead_ratio", "dead%"))
            present = [(k, s) for k, s in diag_keys if metrics.get(k, None) is not None]
            if not present:
                continue
            d_parts = [f"  diag_{name}:"]
            for k, s in present:
                v = metrics[k]
                v = v.item() if isinstance(v, torch.Tensor) else v
                if s.endswith("%"):
                    d_parts.append(f"{s}={v*100:.1f}%")
                else:
                    d_parts.append(f"{s}={v:.4f}")
            logging.info(" ".join(d_parts))
        logging.info("-" * 70)


# =============================================================================
# LightningModule
# =============================================================================

class SlotNarrativeStage1Module(pl.LightningModule):
    """SlotNarrative Stage 1: SA + DINOSAUR L_rec + SlotContrast L_contrast.

    Presence supervision is optional and gated by
    ``cfg.model.presence_estimator.enable``. On real-video Stage 1 it is
    disabled (no GT masks); on MOVi-C ablation runs it can still be turned
    on, in which case the historical L_exist path is added.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.save_hyperparameters(cfg.to_dict())
        self.cfg = cfg

        # ---- Build SlotVideoEncoder ----
        model_cfg = cfg.model
        self.model = build_slot_video_encoder(model_cfg.to_dict())
        self.spatial_size = self.model.spatial_size
        self.num_patches = self.model.num_patches

        # ---- Attention Statistics + Presence Estimator ----
        self.attn_stats = AttentionStatistics(spatial_size=self.spatial_size)

        pres_cfg = model_cfg.get("presence_estimator", {})
        self.use_presence = pres_cfg.get("enable", True)
        if self.use_presence:
            self.presence_estimator = PresenceEstimator(
                slot_dim=model_cfg.slot_attention.slot_dim,
                attn_stats_dim=12,
                hidden_dim=pres_cfg.get("hidden_dim", 128),
                state_embed_dim=pres_cfg.get("state_embed_dim", 16),
            )

        # ---- Losses ----
        loss_cfg = cfg.loss
        contrast_cfg = loss_cfg.get("contrast", {})
        # ``contrast_weight_target``: steady-state weight after delay+warmup.
        # ``contrast_delay_epochs``: epochs of pure DINOSAUR pretraining at the
        #     start of training, during which contrast loss is fully disabled
        #     (forward is short-circuited entirely). This implements the
        #     "DINOSAUR pretrain, then add contrast" strategy in a single run
        #     instead of two separate phases.
        # ``contrast_warmup_epochs``: linear ramp 0 -> target *after* the
        #     delay window (so the effective schedule is:
        #         epoch < delay              : weight = 0
        #         delay <= epoch < delay+warmup : weight = target * progress
        #         epoch >= delay+warmup      : weight = target
        #     ).
        self.contrast_weight_target = float(contrast_cfg.get("weight", 0.5))
        # Step-based schedule is preferred for SRL-style training. If
        # ``start_steps`` is absent, the legacy epoch-based delay/warmup is used.
        self.contrast_start_steps = contrast_cfg.get("start_steps", None)
        self.contrast_start_steps = None if self.contrast_start_steps is None else int(self.contrast_start_steps)
        self.contrast_warmup_steps = int(contrast_cfg.get("warmup_steps", 0))
        self.contrast_delay_epochs = int(contrast_cfg.get("delay_epochs", 0))
        self.contrast_warmup_epochs = int(contrast_cfg.get("warmup_epochs", 0))
        # Back-compat alias used by the boot banner / logs.
        self.contrast_weight = self.contrast_weight_target
        self.contrast_loss_fn = SlotContrastLoss(
            temperature=contrast_cfg.get("temperature", 0.1),
            batch_contrast=contrast_cfg.get("batch_contrast", True),
            normalize=True,
        )

        rec_cfg = loss_cfg.get("reconstruction", {})
        self.rec_weight = rec_cfg.get("weight", 1.0)
        self.rec_loss_fn = ReconstructionLoss(
            loss_type=rec_cfg.get("type", "mse"), normalize=False,
        )

        # ---- Official-style SRL loss schedule ----
        # Prefer step-based scheduling, matching the official SRL/YTVIS recipe:
        #   0   – 10k  : L_base + L_reg        (slot specialization)
        #   10k – 20k  : L_base only           (slot stabilization)
        #   20k+       : L_base + L_CL         (SRL refinement)
        # For our real-video setting, SlotContrast is handled separately and
        # is usually delayed until a later step window.
        srl_cfg = loss_cfg.get("srl", {})
        self.use_srl = bool(srl_cfg.get("enable", False))
        self.srl_schedule_type = str(srl_cfg.get("schedule", "step")).lower()
        # Step-based schedule. If absent, the old ratio schedule is used.
        self.srl_reg_start_steps = int(srl_cfg.get("reg_start_steps", 0))
        self.srl_reg_end_steps = int(srl_cfg.get("reg_end_steps", 10000))
        self.srl_cl_start_steps = int(srl_cfg.get("cl_start_steps", 20000))
        self.srl_cl_warmup_steps = int(srl_cfg.get("cl_warmup_steps", 0))
        # Ratio fallback for old configs.
        self.srl_specialization_end_ratio = float(srl_cfg.get("specialization_end_ratio", 0.15))
        self.srl_stabilization_end_ratio = float(srl_cfg.get("stabilization_end_ratio", 0.35))
        self.srl_cl_weight_target = float(srl_cfg.get("cl_weight", srl_cfg.get("weight", 0.08)))
        self.srl_cl_warmup_ratio = float(srl_cfg.get("cl_warmup_ratio", 0.10))
        self.srl_reg_phase_weight = float(srl_cfg.get("reg_phase_weight", 1.0))

        if self.use_srl:
            slot_dim = int(model_cfg.slot_attention.slot_dim)
            decoder_dim = int(model_cfg.get("decoder", {}).get("hidden_dim", slot_dim))
            contrast_dim = int(srl_cfg.get("contrast_dim", slot_dim))
            patch_sample_size = srl_cfg.get("patch_sample_size", 196)
            if patch_sample_size in [None, "none", "None", 0]:
                patch_sample_size = None

            self.srl_loss_fn = SynergisticRepresentationLoss(
                encoder_dim=slot_dim,
                decoder_dim=decoder_dim,
                contrast_dim=contrast_dim,
                reg_k=srl_cfg.get("reg_k", 5),
                temperature=srl_cfg.get("temperature", 0.1),
                base_temperature=srl_cfg.get("base_temperature", 0.07),
                topk=srl_cfg.get("topk", 8),
                group_frame=srl_cfg.get("group_frame", 2),
                patch_sample_size=patch_sample_size,
                reg_weight=srl_cfg.get("reg_weight", 0.05),
                enc_cons_weight=srl_cfg.get("enc_cons_weight", 1.0),
                dec_cons_weight=srl_cfg.get("dec_cons_weight", 1.0),
                smoothness_weight=srl_cfg.get("smoothness_weight", 0.005),
                spatial_size=(self.spatial_size, self.spatial_size),
            )

        pres_loss_cfg = loss_cfg.get("presence", {})
        self.presence_weight = pres_loss_cfg.get("weight", 0.5)
        if self.use_presence:
            self.presence_loss_fn = PresenceLoss(
                min_area_ratio=pres_loss_cfg.get("min_area_ratio", 0.001),
                exist_weight=pres_loss_cfg.get("exist_weight", 1.0),
                visible_weight=pres_loss_cfg.get("visible_weight", 0.5),
                label_smoothing=pres_loss_cfg.get("label_smoothing", 0.05),
                unmatched_weight=pres_loss_cfg.get("unmatched_weight", 0.3),
            )

        # ---- Content-Anchoring loss (L_align) ----
        # Breaks the channel-code shortcut: forces each slot vector to predict
        # the attention-pooled SigLIP appearance of its own attended region, so
        # appearance must enter the slot geometry AND attention must concentrate
        # on a coherent region. Has a small learned projection head (slot_dim →
        # vision_dim) trained jointly. Supports a step-based warmup like the
        # other losses; disabled by default for clean ablation.
        align_cfg = loss_cfg.get("align", {})
        self.use_align = bool(align_cfg.get("enable", False))
        self.align_weight_target = float(align_cfg.get("weight", 0.5))
        self.align_start_steps = align_cfg.get("start_steps", 0)
        self.align_start_steps = int(self.align_start_steps) if self.align_start_steps is not None else None
        self.align_warmup_steps = int(align_cfg.get("warmup_steps", 0))
        if self.use_align:
            from losses.content_anchor_loss import ContentAnchorLoss
            slot_dim = int(model_cfg.slot_attention.slot_dim)
            self.align_loss_fn = ContentAnchorLoss(
                slot_dim=slot_dim,
                vision_dim=int(align_cfg.get("vision_dim", 1152)),
                proj_hidden=align_cfg.get("proj_hidden", None),
                num_layers=int(align_cfg.get("num_layers", 2)),
                visibility_threshold=float(align_cfg.get("visibility_threshold", 0.5)),
                detach_target=bool(align_cfg.get("detach_target", True)),
            )

        # ---- Optimizer / Scheduler config ----
        # Total step count is resolved at configure_optimizers() time from
        # ``trainer.estimated_stepping_batches`` so cosine works correctly
        # under epoch-based training and arbitrary GPU/batch settings.
        self.optimizer_cfg = cfg.get("optimizer", {})
        self.scheduler_cfg = cfg.get("scheduler", {})

        # ---- In-train slot diagnostics ----
        # Mirrors scripts/visualize_stage1_slot_grid.py:
        #   centroids in normalized [0, 1] coords
        #   positional: std < positional_thr (0.03)
        #   dynamic   : std >= dynamic_thr   (0.07)
        #   dead slot : mass < dead_mass_ratio * per-video median mass
        # Computed batched on each validation step from outputs['attention']
        # (slot-competitive, K-softmax) and outputs['attention_normalized']
        # (patch-normalized, N-softmax). Mass-based metrics only make sense
        # on slot-competitive 'attention'.
        diag_cfg = cfg.get("diagnostics", {})
        self.diag_centroid_enable = bool(diag_cfg.get("enable_centroid_stats", True))
        self.diag_positional_thr = float(diag_cfg.get("centroid_std_positional_threshold", 0.03))
        self.diag_dynamic_thr = float(diag_cfg.get("centroid_std_dynamic_threshold", 0.07))
        self.diag_dead_mass_ratio = float(diag_cfg.get("dead_slot_mass_ratio", 0.05))
        # Fragmentation diagnostics. centroid_std has a blind spot for the
        # "scattered tile" failure mode: a slot whose mass jumps between
        # disconnected tiles every frame still has large centroid_std and
        # passes as "dynamic". To catch this we add two complementary metrics:
        #   mass_concentration_topk: fraction of the slot's spatial-distribution
        #     mass concentrated on the top P% patches. An object-like slot
        #     concentrates mass in a contiguous region, so this is high (>0.6
        #     typically); a fragmented slot spreads mass over many tiles, so
        #     this is low (<0.4).
        #   spatial_dispersion: per-frame second moment of the (mass-normalized)
        #     spatial distribution, sum of var_x + var_y. Reference points:
        #       tight peak (~object)        : < 0.03
        #       uniform over [0,1]^2        : ~0.167 (= 2 * 1/12)
        #       fragmented but image-spread : 0.05 ~ 0.15
        # A slot is flagged as fragmented if mass_concentration is below
        # `fragmentation_concentration_threshold` while spatial_dispersion is
        # above `fragmentation_dispersion_threshold`.
        self.diag_frag_topk_frac = float(diag_cfg.get("fragmentation_topk_fraction", 0.03))
        self.diag_frag_conc_thr = float(diag_cfg.get("fragmentation_concentration_threshold", 0.40))
        self.diag_frag_disp_thr = float(diag_cfg.get("fragmentation_dispersion_threshold", 0.06))
        # Also run the diag on a small subset of training steps for an even
        # finer-grained curve. Disabled by default to keep training_step lean.
        self.diag_train_every_n_steps = int(diag_cfg.get("train_every_n_steps", 0))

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

    def training_step(self, batch, batch_idx):
        frames = batch["video"]
        if frames.dim() == 5 and frames.shape[1] == 3 and frames.shape[2] > 3:
            frames = frames.permute(0, 2, 1, 3, 4)
        frames = frames.float()

        scene_cut_mask = batch.get("scene_cut_mask", None)
        outputs = self.model(
            frames,
            return_features=True,
            return_reconstruction=True,
            scene_cut_mask=scene_cut_mask,
        )
        total_loss = self._compute_losses(outputs, batch, prefix="train")
        self.log("train/loss", total_loss, prog_bar=True, sync_dist=True, on_step=True, on_epoch=True)

        # Optional in-train slot diagnostics (off by default). Useful when
        # we want a finer time-resolution curve than val_check_interval.
        if (
            self.diag_centroid_enable
            and self.diag_train_every_n_steps > 0
            and (self.global_step + 1) % self.diag_train_every_n_steps == 0
        ):
            self._log_slot_centroid_diagnostics(outputs, prefix="train")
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

        scene_cut_mask = batch.get("scene_cut_mask", None)
        outputs = self.model(
            frames,
            return_features=True,
            return_reconstruction=True,
            scene_cut_mask=scene_cut_mask,
        )
        total_loss = self._compute_losses(outputs, batch, prefix="val")
        self.log("val/loss", total_loss, prog_bar=True, sync_dist=True, on_epoch=True)

        # Slot positional-collapse diagnostics: median centroid_std,
        # positional / dynamic / dead slot ratios. Logged every val step and
        # averaged across the validation epoch by PL.
        if self.diag_centroid_enable:
            self._log_slot_centroid_diagnostics(outputs, prefix="val")
        return total_loss

    # ================================================================
    # Slot positional-collapse diagnostics
    # ================================================================

    @staticmethod
    def _slot_centroid_metrics(
        attn: torch.Tensor,
        positional_thr: float,
        dynamic_thr: float,
        dead_mass_ratio: float,
        frag_topk_frac: float = 0.03,
        frag_conc_thr: float = 0.40,
        frag_disp_thr: float = 0.06,
    ) -> Dict[str, torch.Tensor]:
        """Compute batched slot-centroid and fragmentation statistics.

        Args:
            attn: (B, T, K, N) or (B, T, K, H, W) attention.
            positional_thr / dynamic_thr: thresholds on per-(video, slot)
                centroid std (in normalized [0, 1] coords).
            dead_mass_ratio: a slot is "dead" if its mean mass over T is
                below this fraction of the per-video median mass.
            frag_topk_frac: fraction of patches used to compute mass
                concentration (default 10%).
            frag_conc_thr / frag_disp_thr: thresholds used to flag a slot as
                fragmented (low concentration AND high spatial dispersion).

        Returns:
            Dict of scalar tensors with centroid stats plus fragmentation
            metrics (mass_conc_median, spatial_disp_median, frag_ratio).
        """
        if attn.dim() == 4:
            B, T, K, N = attn.shape
            ph = int(math.isqrt(N))
            if ph * ph != N:
                ph = max(int(round(math.sqrt(N))), 1)
            pw = max(N // ph, 1)
            attn = attn.reshape(B, T, K, ph, pw)
        else:
            B, T, K, ph, pw = attn.shape

        attn = attn.detach().float()
        device = attn.device

        ys = torch.linspace(0.0, 1.0, ph, device=device)
        xs = torch.linspace(0.0, 1.0, pw, device=device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")

        mass = attn.sum(dim=(-1, -2)).clamp_min(1e-6)                  # (B, T, K)
        cx = (attn * xx).sum(dim=(-1, -2)) / mass
        cy = (attn * yy).sum(dim=(-1, -2)) / mass
        centroids = torch.stack([cx, cy], dim=-1)                       # (B, T, K, 2)

        if T >= 2:
            std_xy = centroids.std(dim=1, unbiased=False)               # (B, K, 2)
            slot_std = std_xy.norm(dim=-1)                              # (B, K)
        else:
            slot_std = torch.zeros(B, K, device=device)

        mass_mean = mass.mean(dim=1)                                    # (B, K)
        mass_median = mass_mean.median(dim=1, keepdim=True).values.clamp_min(1e-6)
        dead_mask = mass_mean < (dead_mass_ratio * mass_median)
        positional_mask = slot_std < positional_thr
        dynamic_mask = slot_std >= dynamic_thr

        # ---- Fragmentation metrics on the mass-normalized spatial dist ----
        # spatial_dist[b,t,k,h,w] = attn / mass, so sum_{h,w} = 1 for every
        # (b,t,k). This makes the metrics mass-invariant and meaningful for
        # both slot-competitive ('attention', mass<=1) and patch-normalized
        # ('attention_normalized', mass=1) inputs.
        spatial_dist = attn / mass.unsqueeze(-1).unsqueeze(-1)
        N = ph * pw
        k_top = max(1, int(round(N * float(frag_topk_frac))))
        flat = spatial_dist.flatten(-2)                                 # (B, T, K, N)
        topk_vals, _ = flat.topk(k_top, dim=-1)
        mass_concentration = topk_vals.sum(dim=-1)                      # (B, T, K)

        diff_x = xx[None, None, None] - cx[..., None, None]
        diff_y = yy[None, None, None] - cy[..., None, None]
        spatial_var = (spatial_dist * (diff_x.pow(2) + diff_y.pow(2))).sum(dim=(-1, -2))
        # (B, T, K)

        conc_per_slot = mass_concentration.mean(dim=1)                  # (B, K)
        disp_per_slot = spatial_var.mean(dim=1)                         # (B, K)
        frag_mask = (conc_per_slot < float(frag_conc_thr)) & (
            disp_per_slot > float(frag_disp_thr)
        )

        return {
            "median_std": slot_std.median(),
            "mean_std": slot_std.mean(),
            "p25_std": slot_std.flatten().quantile(0.25),
            "p75_std": slot_std.flatten().quantile(0.75),
            "positional_ratio": positional_mask.float().mean(),
            "dynamic_ratio": dynamic_mask.float().mean(),
            "dead_ratio": dead_mask.float().mean(),
            "mass_mean": mass_mean.mean(),
            "mass_conc_median": conc_per_slot.median(),
            "mass_conc_mean": conc_per_slot.mean(),
            "spatial_disp_median": disp_per_slot.median(),
            "spatial_disp_mean": disp_per_slot.mean(),
            "frag_ratio": frag_mask.float().mean(),
        }

    def _log_slot_centroid_diagnostics(self, outputs: Dict[str, Any], prefix: str = "val") -> None:
        """Log centroid_std/positional/dynamic/dead metrics for both
        'attention' (slot-competitive, used for segmentation) and
        'attention_normalized' (patch-distribution, used for stats).
        """
        attn_seg = outputs.get("attention", None)         # sum_K = 1
        attn_obs = outputs.get("attention_normalized", None)  # sum_N = 1
        if attn_seg is None and attn_obs is None:
            return

        log_kw = {"sync_dist": True, "on_epoch": True}
        if prefix == "train":
            log_kw["on_step"] = True

        for name, attn in (("seg", attn_seg), ("obs", attn_obs)):
            if attn is None:
                continue
            metrics = self._slot_centroid_metrics(
                attn,
                positional_thr=self.diag_positional_thr,
                dynamic_thr=self.diag_dynamic_thr,
                dead_mass_ratio=self.diag_dead_mass_ratio,
                frag_topk_frac=self.diag_frag_topk_frac,
                frag_conc_thr=self.diag_frag_conc_thr,
                frag_disp_thr=self.diag_frag_disp_thr,
            )
            base = f"{prefix}/diag_{name}"
            # Mass-based metrics are only meaningful on the slot-competitive
            # 'attention' (rows sum to 1 over slots, so mass = how much of
            # the frame this slot "owns"). For 'attention_normalized'
            # (rows sum to 1 over patches), mass is identically 1.
            for mname, mval in metrics.items():
                if name != "seg" and mname in {"dead_ratio", "mass_mean"}:
                    continue
                self.log(f"{base}/{mname}", mval, **log_kw)

    # ================================================================
    # Loss computation
    # ================================================================

    def _compute_losses(self, outputs, batch, prefix="train"):
        device = outputs['slots'].device
        slots = outputs['slots']          # (B, T, K, D)
        # IMPORTANT: 'attention' is slot-competitive (sum_k=1), used for argmax/segmentation.
        # 'attention_normalized' is patch-distribution (sum_n=1), used for spatial statistics
        # and presence loss matching. Fall back to 'attention' for old encoder compatibility.
        attention_seg = outputs['attention']  # for segmentation (argmax over slots)
        attention_obs = outputs.get('attention_normalized', attention_seg)  # for stats
        scene_cut_mask = batch.get("scene_cut_mask", outputs.get("scene_cut_mask", None))
        if scene_cut_mask is not None:
            scene_cut_mask = scene_cut_mask.to(device=device, dtype=torch.bool)
            if scene_cut_mask.dim() == 1:
                scene_cut_mask = scene_cut_mask.unsqueeze(0).expand(slots.shape[0], -1)
            scene_cut_mask = scene_cut_mask[:, : max(slots.shape[1] - 1, 0)]
            contrast_pair_mask = ~scene_cut_mask
        else:
            contrast_pair_mask = None
        total_loss = torch.tensor(0.0, device=device)

        log_kw = {"sync_dist": True, "on_epoch": True}
        if prefix == "train":
            log_kw["on_step"] = True

        # L_contrast schedule: prefer step-based start/warmup.
        # Effective weight is 0 before the start step/epoch, and forward is
        # short-circuited to avoid unnecessary contrast computation.
        effective_contrast_weight = 0.0
        if self.contrast_weight_target > 0:
            if self.contrast_start_steps is not None:
                step = int(self.global_step)
                if step >= self.contrast_start_steps:
                    if self.contrast_warmup_steps > 0:
                        ramp = min(1.0, float(step - self.contrast_start_steps) / max(self.contrast_warmup_steps, 1))
                    else:
                        ramp = 1.0
                    effective_contrast_weight = self.contrast_weight_target * ramp
            elif self.current_epoch >= self.contrast_delay_epochs:
                epoch_after_delay = self.current_epoch - self.contrast_delay_epochs
                if self.contrast_warmup_epochs > 0:
                    ramp = min(1.0, float(epoch_after_delay) / max(self.contrast_warmup_epochs, 1))
                    effective_contrast_weight = self.contrast_weight_target * ramp
                else:
                    effective_contrast_weight = self.contrast_weight_target

        if effective_contrast_weight > 0:
            contrast_out = self.contrast_loss_fn(slots, mask=contrast_pair_mask)
            total_loss = total_loss + effective_contrast_weight * contrast_out['loss']
            self.log(f"{prefix}/loss_contrast", contrast_out['loss'], **log_kw)
            self.log(f"{prefix}/contrast_weight_eff", effective_contrast_weight, **log_kw)
            self.log(f"{prefix}/contrast_acc", contrast_out.get('accuracy', 0.0), **log_kw)
            self.log(f"{prefix}/contrast_valid_pair_rate", contrast_out.get('valid_pair_rate', 1.0), **log_kw)
        else:
            self.log(f"{prefix}/contrast_weight_eff", 0.0, **log_kw)
        if scene_cut_mask is not None:
            self.log(f"{prefix}/scene_cut_rate", scene_cut_mask.float().mean(), **log_kw)

        # L_align (content anchoring) — step-based warmup like contrast.
        if self.use_align:
            effective_align_weight = 0.0
            if self.align_weight_target > 0:
                step = int(self.global_step)
                start = self.align_start_steps if self.align_start_steps is not None else 0
                if step >= start:
                    if self.align_warmup_steps > 0:
                        ramp = min(1.0, float(step - start) / max(self.align_warmup_steps, 1))
                    else:
                        ramp = 1.0
                    effective_align_weight = self.align_weight_target * ramp

            vfeat = outputs.get("vision_features", None)
            if effective_align_weight > 0 and vfeat is not None:
                p_vis_align = outputs.get("p_visible", None)
                # Soft occupancy from slot-competitive attention (sum_k=1):
                # how much of the frame this slot owns. Used to down-weight
                # empty/diffuse slots when no hard p_visible is available.
                slot_mass = attention_seg.mean(dim=-1) if p_vis_align is None else None  # (B,T,K)
                align_out = self.align_loss_fn(
                    slots=slots,
                    attention_normalized=attention_obs,
                    vision_features=vfeat,
                    p_visible=p_vis_align,
                    slot_mass=slot_mass,
                )
                total_loss = total_loss + effective_align_weight * align_out["loss"]
                self.log(f"{prefix}/loss_align", align_out["loss"], **log_kw)
                self.log(f"{prefix}/align_cos", align_out["align_cos"], **log_kw)
                self.log(f"{prefix}/align_weight_eff", effective_align_weight, **log_kw)
            else:
                self.log(f"{prefix}/align_weight_eff", 0.0, **log_kw)

        # L_rec
        if 'reconstruction' in outputs and 'reconstruction_target' in outputs:
            rec_out = self.rec_loss_fn(outputs['reconstruction'], outputs['reconstruction_target'])
            total_loss = total_loss + self.rec_weight * rec_out['loss']
            self.log(f"{prefix}/loss_rec", rec_out['loss'], **log_kw)

        # Official-style SRL schedule.
        # Step mode: 0-reg_end L_reg; reg_end-cl_start off; cl_start+ L_CL.
        # Ratio mode remains available for backwards compatibility.
        if self.use_srl:
            srl_mode = "none"
            effective_srl_weight = 0.0
            if self.srl_schedule_type == "step":
                step = int(self.global_step)
                if self.srl_reg_start_steps <= step < self.srl_reg_end_steps:
                    srl_mode = "reg"
                    effective_srl_weight = self.srl_reg_phase_weight
                elif step >= self.srl_cl_start_steps:
                    srl_mode = "cl"
                    if self.srl_cl_warmup_steps > 0:
                        cl_ramp = min(1.0, float(step - self.srl_cl_start_steps) / max(self.srl_cl_warmup_steps, 1))
                    else:
                        cl_ramp = 1.0
                    effective_srl_weight = self.srl_cl_weight_target * cl_ramp
            else:
                max_epochs = max(int(getattr(self.trainer, "max_epochs", 1) or 1), 1)
                progress = float(self.current_epoch) / float(max_epochs)
                if progress < self.srl_specialization_end_ratio:
                    srl_mode = "reg"
                    effective_srl_weight = self.srl_reg_phase_weight
                elif progress >= self.srl_stabilization_end_ratio:
                    srl_mode = "cl"
                    denom = max(self.srl_cl_warmup_ratio, 1e-8)
                    cl_ramp = min(1.0, max(0.0, (progress - self.srl_stabilization_end_ratio) / denom))
                    effective_srl_weight = self.srl_cl_weight_target * cl_ramp

            if srl_mode != "none" and effective_srl_weight > 0:
                srl_out = self.srl_loss_fn(
                    encoder_attn=attention_seg,
                    decoder_masks=outputs.get('decoder_masks', None),
                    slots=slots,
                    encoder_features=outputs.get('features', None),
                    decoder_features=outputs.get('decoder_features', None),
                    same_shot_pair_mask=contrast_pair_mask,
                    mode=srl_mode,
                )
                total_loss = total_loss + effective_srl_weight * srl_out['loss']
                self.log(f"{prefix}/loss_srl", srl_out['loss'], **log_kw)
                self.log(f"{prefix}/srl_weight_eff", effective_srl_weight, **log_kw)
                self.log(f"{prefix}/srl_phase_reg", 1.0 if srl_mode == "reg" else 0.0, **log_kw)
                self.log(f"{prefix}/srl_phase_cl", 1.0 if srl_mode == "cl" else 0.0, **log_kw)
                for name in ['loss_reg', 'loss_enc_cons', 'loss_dec_cons', 'loss_smoothness']:
                    if name in srl_out:
                        self.log(f"{prefix}/srl_{name}", srl_out[name], **log_kw)
            else:
                self.log(f"{prefix}/srl_weight_eff", 0.0, **log_kw)

        # L_exist
        segmentations = batch.get("segmentations", None)
        if self.use_presence and segmentations is not None:
            stats = self.attn_stats(
                attention_obs,
                attention_slot_normalized=attention_seg,
            )
            pres_out = self.presence_estimator(slots, stats)
            pres_loss_out = self.presence_loss_fn(
                logits_exist=pres_out['logits_exist'],
                logits_visible=pres_out['logits_visible'],
                attention=attention_obs,
                segmentations=segmentations,
                spatial_size=self.spatial_size,
            )
            total_loss = total_loss + self.presence_weight * pres_loss_out['loss']
            self.log(f"{prefix}/loss_presence", pres_loss_out['loss'], **log_kw)
            self.log(f"{prefix}/exist_f1", pres_loss_out['exist_f1'], **log_kw)
            self.log(f"{prefix}/visible_f1", pres_loss_out['visible_f1'], **log_kw)

        return total_loss

    # ================================================================
    # Optimizer + Scheduler
    # ================================================================

    def _resolve_total_steps(self) -> int:
        """Total optimizer steps for the run, using PL's estimator when possible.

        Falls back to legacy ``trainer.max_steps`` if estimation isn't
        available (e.g. fast_dev_run).
        """
        if self.trainer.max_steps and self.trainer.max_steps > 0:
            return int(self.trainer.max_steps)
        try:
            est = int(self.trainer.estimated_stepping_batches)
            if est > 0:
                return est
        except Exception:
            pass
        # Last resort: 1 epoch worth of steps.
        return max(1, len(self.trainer.train_dataloader) if hasattr(self.trainer, "train_dataloader") else 1)

    def _resolve_warmup_steps(self, total_steps: int) -> int:
        """Resolve warmup window from yaml (warmup_epochs preferred, then warmup_steps)."""
        if "warmup_epochs" in self.scheduler_cfg:
            warmup_epochs = float(self.scheduler_cfg.get("warmup_epochs", 1))
            max_epochs = max(int(self.trainer.max_epochs or 1), 1)
            return max(1, int(round(warmup_epochs * total_steps / max_epochs)))
        return int(self.scheduler_cfg.get("warmup_steps", 2500))

    def configure_optimizers(self):
        params = filter(lambda p: p.requires_grad, self.parameters())

        opt_name = self.optimizer_cfg.get("name", "adam").lower()
        lr = self.optimizer_cfg.get("lr", 4e-4)
        weight_decay = self.optimizer_cfg.get("weight_decay", 0.0)
        betas = tuple(self.optimizer_cfg.get("betas", [0.9, 0.999]))

        if opt_name == "adamw":
            optimizer = torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)
        elif opt_name == "adam":
            optimizer = torch.optim.Adam(params, lr=lr, betas=betas, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer: {opt_name}")

        if not self.scheduler_cfg:
            return optimizer

        sched_name = self.scheduler_cfg.get("name", "cosine").lower()
        total_steps = self._resolve_total_steps()
        warmup_steps = self._resolve_warmup_steps(total_steps)

        if self.trainer.is_global_zero:
            logging.info(
                f"Scheduler: {sched_name} | total_steps={total_steps} | "
                f"warmup_steps={warmup_steps}"
            )

        if sched_name == "exp_decay_with_warmup":
            decay_steps = self.scheduler_cfg.get("decay_steps", total_steps)
            decay_rate = self.scheduler_cfg.get("decay_rate", 0.5)

            def lr_lambda(step):
                if step < warmup_steps:
                    return step / max(warmup_steps, 1)
                else:
                    decay_step = step - warmup_steps
                    effective_decay_steps = max(decay_steps - warmup_steps, 1)
                    return decay_rate ** (decay_step / effective_decay_steps)

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
            }

        elif sched_name == "cosine":
            min_lr = self.scheduler_cfg.get("min_lr", 1e-6)

            def lr_lambda(step):
                if step < warmup_steps:
                    return step / max(warmup_steps, 1)
                else:
                    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
                    progress = min(progress, 1.0)
                    return max(min_lr / lr, 0.5 * (1 + math.cos(math.pi * progress)))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
            }

        return optimizer


# =============================================================================
# Setup & Main
# =============================================================================

def setup_logging(output_dir: Path, rank: int = 0):
    if rank != 0:
        return
    log_file = output_dir / "train.log"
    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_file, mode='a')
    fh.setFormatter(formatter)
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(fh)
    root.addHandler(ch)


def parse_args():
    parser = argparse.ArgumentParser(description="SlotNarrative Stage 1")
    parser.add_argument("--config", type=str, default="configs/slotnarrative_stage1.yaml",
                        help="Single yaml config; data settings are inlined under `data:`.")
    parser.add_argument("--output_dir", type=str, default="./outputs/slotnarrative_stage1")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--precision", type=str, default="bf16-mixed")
    parser.add_argument("--strategy", type=str, default="auto")
    parser.add_argument(
        "--nccl_timeout_min", type=int, default=60,
        help="DDP/NCCL collective timeout in minutes. Default PyTorch is 30; "
             "bumped here because video decode hangs can stall one rank.",
    )
    parser.add_argument("--max_epochs", type=int, default=None,
                        help="Override trainer.max_epochs from yaml. For step-based runs this is usually -1.")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Override trainer.max_steps from yaml. Use 100000 for the official-style SRL schedule.")
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--load_from", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast_dev_run", action="store_true")
    parser.add_argument("--limit_train_batches", type=float, default=1.0)
    parser.add_argument("--limit_val_batches", type=float, default=1.0)
    parser.add_argument("--disable_progress_bar", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rank = int(os.environ.get("LOCAL_RANK", 0))
    setup_logging(output_dir, rank)

    # ---- Configs ----
    cfg = load_config(args.config)
    trainer_cfg = cfg.get("trainer", {})
    max_steps = args.max_steps if args.max_steps is not None else trainer_cfg.get("max_steps", -1)
    max_epochs = args.max_epochs if args.max_epochs is not None else trainer_cfg.get("max_epochs", 60)
    log_every = trainer_cfg.get("log_every_n_steps", 1000)
    val_check_interval = trainer_cfg.get("val_check_interval", None)
    check_val_every_n_epoch = trainer_cfg.get("check_val_every_n_epoch", 1)
    # For step-based training with a fixed val_check_interval in steps, Lightning
    # should not wait for epoch boundaries.
    if max_steps is not None and int(max_steps) > 0 and val_check_interval is not None:
        check_val_every_n_epoch = None
    grad_clip = trainer_cfg.get("gradient_clip_val", 1.0)

    # ---- Data (inline from cfg.data; supports real_video by default) ----
    data_type = cfg.get("data_type", "real_video")
    if data_type == "real_video":
        data_cfg = cfg.get("data", {})
        if not data_cfg.get("video_dir"):
            raise ValueError("cfg.data.video_dir is required for data_type=real_video")
        scene_cfg = data_cfg.get("scene_cut", {})
        aug_cfg = data_cfg.get("spatial_aug", {})
        data_module = VideoChatGPTDataModule(
            video_dir=data_cfg.get("video_dir"),
            num_frames=data_cfg.get("num_frames", 100),
            image_size=data_cfg.get("image_size", 384),
            batch_size=data_cfg.get("batch_size", 16),
            num_workers=data_cfg.get("num_workers", 8),
            val_ratio=data_cfg.get("val_ratio", 0.02),
            normalize_type='siglip',
            horizontal_flip=data_cfg.get("horizontal_flip", True),
            prefetch_factor=data_cfg.get("prefetch_factor", 4),
            chunk_size=data_cfg.get("chunk_size", None),
            scene_cut_enabled=scene_cfg.get("enable", False),
            scene_cut_method=scene_cfg.get("method", "hsv_bhattacharyya"),
            scene_cut_threshold=scene_cfg.get("threshold", 0.35),
            scene_cut_h_bins=scene_cfg.get("h_bins", 50),
            scene_cut_s_bins=scene_cfg.get("s_bins", 60),
            scene_cut_prefer_same_shot_chunks=scene_cfg.get("prefer_same_shot_chunks", False),
            scene_cut_max_retries=scene_cfg.get("max_retries", 3),
            spatial_aug_enable=bool(aug_cfg.get("enable", False)),
            crop_scale_range=tuple(aug_cfg.get("crop_scale_range", (0.7, 1.0))),
            crop_ratio_range=tuple(aug_cfg.get("crop_ratio_range", (0.9, 1.1))),
        )
    elif data_type == "movi":
        # MOVi-C ablation path: cfg.data must point at a movi data config file,
        # e.g. data: { config: configs/data/movi_c_stage1.yaml, data_dir: ./dataset }
        movi_cfg = cfg.get("data", {})
        sub_config = movi_cfg.get("config")
        sub_data_dir = movi_cfg.get("data_dir", "./dataset")
        if not sub_config:
            raise ValueError(
                "cfg.data.config is required for data_type=movi; point it at a "
                "MOVi data yaml (e.g. configs/data/movi_c_stage1.yaml)."
            )
        sub_data_cfg = load_config(sub_config)
        data_module = datamodules.build(sub_data_cfg, data_dir=sub_data_dir)
    else:
        raise ValueError(f"Unknown data_type: {data_type}")

    # ---- Model ----
    module = SlotNarrativeStage1Module(cfg)

    # ---- Load from / Resume ----
    trainer_ckpt_path = None

    if args.load_from and os.path.exists(args.load_from):
        if rank == 0:
            logging.info(f"Loading weights from: {args.load_from} (training starts from epoch 0)")
        ckpt = torch.load(args.load_from, map_location='cpu')
        state_dict = ckpt.get('state_dict', ckpt)
        missing, unexpected = module.load_state_dict(state_dict, strict=False)
        if rank == 0:
            logging.info(f"  Missing: {len(missing)}, Unexpected: {len(unexpected)}")

    if args.resume_from:
        if rank == 0:
            logging.info(f"Resuming full state from: {args.resume_from}")
        trainer_ckpt_path = args.resume_from

    # ---- Print info ----
    if rank == 0:
        logging.info("=" * 70)
        logging.info("SlotNarrative Stage 1 Training (Scene-aware DINOSAUR + official-style SRL + SlotContrast)")
        logging.info("=" * 70)
        if max_steps is not None and int(max_steps) > 0:
            logging.info(f"Max steps: {max_steps} | Max epochs: {max_epochs} | Val interval: {val_check_interval}")
        else:
            logging.info(f"Max epochs: {max_epochs} | Val every {check_val_every_n_epoch} epoch(s)")
        loss_banner = (
            f"Loss weights: L_rec={module.rec_weight}, "
            f"L_contrast={module.contrast_weight_target}, "
            f"L_srl_cl={getattr(module, 'srl_cl_weight_target', 0.0)}"
        )
        if module.contrast_weight_target == 0:
            loss_banner += " (DISABLED — pure DINOSAUR)"
        else:
            schedule_parts = []
            if module.contrast_start_steps is not None:
                schedule_parts.append(f"start {module.contrast_start_steps} steps")
                if module.contrast_warmup_steps > 0:
                    schedule_parts.append(f"warmup {module.contrast_warmup_steps} steps")
            else:
                if module.contrast_delay_epochs > 0:
                    schedule_parts.append(f"delay {module.contrast_delay_epochs} epochs")
                if module.contrast_warmup_epochs > 0:
                    schedule_parts.append(f"warmup {module.contrast_warmup_epochs} epochs")
            if schedule_parts:
                loss_banner += f"  [{', '.join(schedule_parts)}]"
        if module.use_presence:
            loss_banner += f", L_exist={module.presence_weight}"
        logging.info(loss_banner)
        if module.diag_centroid_enable:
            diag_banner = (
                f"Slot diagnostics: ON | "
                f"positional<{module.diag_positional_thr} | "
                f"dynamic>={module.diag_dynamic_thr} | "
                f"dead_mass<{module.diag_dead_mass_ratio} * median"
            )
            if module.diag_train_every_n_steps > 0:
                diag_banner += f" | train_every={module.diag_train_every_n_steps} steps"
            logging.info(diag_banner)
            logging.info(
                f"  Fragmentation: top{int(module.diag_frag_topk_frac * 100)}% "
                f"conc<{module.diag_frag_conc_thr} AND "
                f"disp>{module.diag_frag_disp_thr} -> flagged"
            )
        total_p = sum(p.numel() for p in module.parameters())
        train_p = sum(p.numel() for p in module.parameters() if p.requires_grad)
        logging.info(f"Params: {total_p/1e6:.2f}M total, {train_p/1e6:.2f}M trainable")
        logging.info("=" * 70)

    # ---- Callbacks ----
    callbacks = []

    # Checkpoint: best by validation loss (monitor specified in yaml).
    # Real video has no GT masks, so we don't track segmentation metrics here;
    # the loss-based monitor (val/loss or val/loss_rec) is the only signal.
    monitor_key = cfg.get("checkpoint", {}).get("monitor", "val/loss")
    monitor_mode = cfg.get("checkpoint", {}).get("mode", "min")
    monitor_short = monitor_key.replace("/", "_")
    ckpt_best = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        filename=f"epoch{{epoch:03d}}-step{{step:06d}}-{monitor_short}{{{monitor_key}:.4f}}",
        save_top_k=1,
        monitor=monitor_key,
        mode=monitor_mode,
        every_n_epochs=check_val_every_n_epoch,
        save_last=True,
        auto_insert_metric_name=False,
    )
    callbacks.append(ckpt_best)

    callbacks.append(LearningRateMonitor(logging_interval="step"))
    callbacks.append(TrainingSummaryCallback(log_every_n_steps=log_every))
    callbacks.append(StepProgressBar())

    # ---- Milestone checkpoints (optional) ----
    # Save **immutable** snapshots right before risky loss phases activate, so
    # we can ``--resume_from`` them if positional collapse shows up afterwards.
    # Auto-derive from the loss schedule (cl_start_steps, contrast.start_steps)
    # and allow yaml overrides via cfg.checkpoint.milestones.
    #
    # Disable entirely by setting ``cfg.checkpoint.milestones_enabled: false``.
    ckpt_cfg = cfg.get("checkpoint", {}) or {}
    milestones_enabled = bool(ckpt_cfg.get("milestones_enabled", True))
    if milestones_enabled:
        auto_milestones = []
        srl_cfg = cfg.get("loss", {}).get("srl", {}) or {}
        if srl_cfg.get("enable", False):
            cl_start = int(srl_cfg.get("cl_start_steps", 0))
            if cl_start > 0:
                auto_milestones.append(("before_lcl", max(cl_start - 1, 0)))
        contrast_cfg = cfg.get("loss", {}).get("contrast", {}) or {}
        if contrast_cfg.get("weight", 0.0) > 0:
            sc_start = contrast_cfg.get("start_steps", None)
            if sc_start is not None and int(sc_start) > 0:
                auto_milestones.append(("before_lsc", max(int(sc_start) - 1, 0)))

        yaml_milestones = []
        for m in ckpt_cfg.get("milestones", []) or []:
            if isinstance(m, dict) and "name" in m and "step" in m:
                yaml_milestones.append((str(m["name"]), int(m["step"])))

        # Yaml overrides auto-derived ones with the same name.
        merged = {n: s for n, s in auto_milestones}
        for n, s in yaml_milestones:
            merged[n] = s
        if merged:
            callbacks.append(
                MilestoneCheckpoint(
                    milestones=sorted(merged.items(), key=lambda x: x[1]),
                    dirpath=output_dir / "checkpoints",
                )
            )
            if rank == 0:
                ms = ", ".join(f"{n}@{s}" for n, s in sorted(merged.items(), key=lambda x: x[1]))
                logging.info(f"Milestone checkpoints: {ms}")
    elif rank == 0:
        logging.info("Milestone checkpoints: DISABLED via cfg.checkpoint.milestones_enabled=false")

    # ---- Loggers ----
    loggers = [
        TensorBoardLogger(save_dir=str(output_dir), name="tensorboard", default_hp_metric=False),
        CSVLogger(save_dir=str(output_dir), name="csv_logs"),
    ]

    # ---- Trainer ----
    # Build DDPStrategy explicitly so we can extend the NCCL collective
    # timeout. Default PyTorch DDP timeout is 30 min, which is too short
    # when an h264 video decode hangs one rank for several minutes.
    if args.devices <= 1:
        strategy: Any = "auto"
    else:
        requested = args.strategy if args.strategy != "auto" else "ddp_find_unused_parameters_true"
        find_unused = "find_unused_parameters_true" in requested
        strategy = DDPStrategy(
            find_unused_parameters=find_unused,
            timeout=timedelta(minutes=int(args.nccl_timeout_min)),
        )
        if rank == 0:
            logging.info(
                f"DDP strategy: find_unused_parameters={find_unused}, "
                f"NCCL timeout={args.nccl_timeout_min} min"
            )

    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        strategy=strategy,
        max_epochs=max_epochs,
        max_steps=max_steps,
        precision=args.precision,
        default_root_dir=str(output_dir),
        log_every_n_steps=log_every,
        gradient_clip_val=grad_clip,
        check_val_every_n_epoch=check_val_every_n_epoch,
        val_check_interval=val_check_interval,
        callbacks=callbacks,
        logger=loggers,
        enable_checkpointing=True,
        enable_progress_bar=False,
        fast_dev_run=args.fast_dev_run,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        num_sanity_val_steps=2,
    )

    trainer.fit(module, datamodule=data_module, ckpt_path=trainer_ckpt_path)

    # ---- Post-training: copy best checkpoint and cleanup ----
    if trainer.is_global_zero:
        ckpt_dir = output_dir / "checkpoints"

        logging.info("=" * 70)
        logging.info("Training completed!")

        # Copy best ckpt (selected by yaml-configured monitor)
        if ckpt_best.best_model_path and Path(ckpt_best.best_model_path).exists():
            dst = ckpt_dir / "best.ckpt"
            shutil.copy(ckpt_best.best_model_path, dst)
            logging.info(f"Best {monitor_key}: {ckpt_best.best_model_score:.4f} → {dst}")

        # Cleanup: delete intermediate per-epoch checkpoints, keep best + last
        keep = {"best.ckpt", "last.ckpt"}
        for ckpt_file in ckpt_dir.glob("epoch*.ckpt"):
            if ckpt_file.name not in keep:
                ckpt_file.unlink()
                logging.info(f"  Removed intermediate: {ckpt_file.name}")

        logging.info("=" * 70)


if __name__ == "__main__":
    main()