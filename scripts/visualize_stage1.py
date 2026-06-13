"""
Stage 1 / Stage 2 Output Visualization & Diagnostic
====================================================

Goal: After Stage 1 (DINOSAUR + delayed SlotContrast) or Stage 2 (Object State
Space Model) finishes training on real video, verify visually whether the
representation pipeline is healthy. Loss numbers alone are insufficient.

Stage 1 — 4 panels per video:
  1. Slot attention overlays on representative frames
     → GOOD: each slot consistently highlights ONE coherent object
            across frames (a person, a car, a hand, etc.)
     → BAD : slot attention is diffuse / never overlaps with any object /
            forms a fixed spatial pattern (slot 0 = top-left always,
            slot 1 = top-right always) regardless of video content

  2. Per-slot soft attention (``attention_normalized``, patch sum_n=1)
     One frame, K panels: slot 0 … slot K-1 heatmaps (no argmax)

  3. Slot argmax segmentation (optional, ``--no_argmax`` to skip)
     Uses slot-competitive ``attention`` (sum_k=1); can amplify noise

  4. Slot identity-collapse check (cos(slot_t, slot_{t+1}) per slot)
     → HEALTHY: 0.7 - 0.97 (slots vary frame to frame as scene evolves)
     → DEGENERATE: > 0.99 mean across all slots
            (slots are nearly constant = "slot-as-init" failure mode)
     → ALSO BAD: < 0.3 (slots are random noise = SA didn't converge)

  4. Reconstruction error per patch heatmap
     → GOOD: error is roughly uniform across the frame
     → BAD : strong spatial bias toward frame center / edges
            (decoder learned a position-only mean shortcut, slots are bypassed)

Stage 2 — same 4 panels (frozen SA backbone) plus:
  5. Presence curves (p_visible / p_exist per slot over time)
  6. Trajectory state identity (cos between consecutive traj states)
  7. Centroid trails overlaid on frames (object motion in patch space)
  8. (optional) Persistent state vs raw traj when memory bank is enabled

Usage (Stage 1):
    python scripts/visualize_stage1.py \\
        --stage 1 \\
        --checkpoint outputs/stage1_8chunk/checkpoints/best.ckpt \\
        --config configs/slotnarrative_stage1.yaml \\
        --video_dir /path/to/videos \\
        --output_dir outputs/stage1_diag

Usage (Stage 2):
    python scripts/visualize_stage1.py \\
        --stage 2 \\
        --checkpoint outputs/stage2_real_8chunk/checkpoints/best.ckpt \\
        --config configs/stage2_real_video.yaml \\
        --video_dir /path/to/videos \\
        --output_dir outputs/stage2_diag \\
        --num_frames 100

You can pass specific videos with --video_ids (space-separated).
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Stabilize decord
os.environ.setdefault("DECORD_EOF_RETRY_MAX", "20480")
os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")

_ROOT = Path(__file__).parent.parent
_SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_SCRIPTS))

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image

from models.slot_video_encoder import build_slot_video_encoder
from data.video_chatgpt_dataset import load_video as load_video_vcg
from utils.config import load_config
from train_stage2 import Stage2UnifiedModule


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


# Colormap for K=11 slot segmentation (distinct, color-blind-friendlyish)
SLOT_COLORS = np.array(
    [
        [228, 26, 28],   # red
        [55, 126, 184],  # blue
        [77, 175, 74],   # green
        [152, 78, 163],  # purple
        [255, 127, 0],   # orange
        [255, 255, 51],  # yellow
        [166, 86, 40],   # brown
        [247, 129, 191], # pink
        [153, 153, 153], # gray
        [0, 204, 204],   # cyan
        [204, 0, 204],   # magenta
    ],
    dtype=np.float32,
) / 255.0


# =============================================================================
# Model loading
# =============================================================================
def _strip_prefix(state_dict: dict, prefix: str) -> dict:
    """Keep only keys with ``prefix`` and remove it."""
    plen = len(prefix)
    return {k[plen:]: v for k, v in state_dict.items() if k.startswith(prefix)}


def _load_stage1_encoder(config_path: str, checkpoint_path: str, device: torch.device):
    """Build SlotVideoEncoder and load Stage-1 weights into it."""
    cfg = load_config(config_path)
    model = build_slot_video_encoder(cfg.to_dict() if hasattr(cfg, "to_dict") else cfg)

    logging.info(f"Loading Stage-1 ckpt: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)

    mapped = _strip_prefix(state_dict, "model.")
    if len(mapped) == 0:
        mapped = {k: v for k, v in state_dict.items() if not k.startswith("trajectory_")}

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    logging.info(
        f"  Loaded {len(mapped)} keys; missing {len(missing)}, unexpected {len(unexpected)}"
    )
    if missing:
        logging.info(f"    First few missing: {missing[:5]}")
    if unexpected:
        logging.info(f"    First few unexpected: {unexpected[:5]}")

    for name in ["vision_encoder", "feature_adapter", "slot_attention",
                 "predictor", "decoder"]:
        n = sum(1 for k in mapped if k.startswith(name + "."))
        logging.info(f"    {name}.* : {n} keys")

    return model.to(device).eval(), cfg


def _load_stage2_module(config_path: str, checkpoint_path: str, device: torch.device):
    """Build Stage2UnifiedModule and load a Stage-2 Lightning checkpoint."""
    cfg = load_config(config_path)
    module = Stage2UnifiedModule(cfg)

    logging.info(f"Loading Stage-2 ckpt: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)

    missing, unexpected = module.load_state_dict(state_dict, strict=False)
    logging.info(
        f"  Loaded {len(state_dict)} keys; missing {len(missing)}, unexpected {len(unexpected)}"
    )
    if missing:
        logging.info(f"    First few missing: {missing[:5]}")
    if unexpected:
        logging.info(f"    First few unexpected: {unexpected[:5]}")

    for name in ["model", "trajectory_encoder", "traj_pred_head",
                 "presence_estimator", "memory"]:
        n = sum(1 for k in state_dict if k.startswith(name + "."))
        if n > 0:
            logging.info(f"    {name}.* : {n} keys")

    module = module.to(device).eval()
    if getattr(module, "_sa_frozen", False):
        module.model.eval()
    return module, cfg


def _np_batch0(x):
    if x is None:
        return None
    return x[0].detach().cpu().float().numpy()


@torch.inference_mode()
def _run_stage2_forward(module: Stage2UnifiedModule, frames_norm: torch.Tensor) -> dict:
    """Run Stage-2 observation → trajectory → presence → memory pipeline."""
    outputs = module.model(
        frames_norm, return_features=True, return_reconstruction=True,
    )
    attention = outputs["attention"]
    attn_for_obs = outputs.get("attention_normalized", attention)
    attn_slot_norm = attention
    vision_features = outputs.get("vision_features")

    obs_in = attn_for_obs.detach()
    vf = vision_features.detach() if vision_features is not None else None
    asn = attn_slot_norm.detach()

    observation = module.obs_extractor(
        obs_in, vf, attention_slot_normalized=asn,
    )
    traj = module.trajectory_encoder(observation)

    result = {
        "encoder_outputs": outputs,
        "observation": observation,
        "traj": traj,
        "centroids": module.obs_extractor.get_centroids(observation),
    }

    if module.enable_presence:
        spatial_stats = module.obs_extractor.get_spatial_stats(observation)
        presence_out = module.presence_estimator(outputs["slots"], spatial_stats.detach())
        result["p_visible"] = presence_out["p_visible"]
        result["p_exist"] = presence_out.get("p_exist")

        if module.enable_memory:
            centroids = result["centroids"]
            if module.memory_phase == "A":
                result["persistent"] = module.memory(traj, presence_out["p_visible"])
            else:
                mem_out = module.memory(
                    states=traj,
                    slots=outputs["slots"],
                    p_visible=presence_out["p_visible"],
                    centroids=centroids,
                    p_exist=presence_out.get("p_exist"),
                    observations=observation,
                    attention=obs_in,
                    vision_features=vf,
                )
                result["persistent"] = mem_out["persistent_states"]
                result["reid_events"] = mem_out["reid_events"]

    return result


def _normalize_video(frames_np: np.ndarray) -> torch.Tensor:
    """(T,H,W,3) uint8 → (1,T,3,H,W) float, SigLIP-normalized."""
    frames = torch.from_numpy(frames_np).float() / 255.0
    frames = frames.permute(0, 3, 1, 2)  # (T,3,H,W)
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    frames = (frames - mean) / std
    return frames.unsqueeze(0)


def _attention_to_heatmap(attn_2d: np.ndarray, target_h: int, target_w: int):
    """Resize attention map (Hp, Wp) to (target_h, target_w) for overlay."""
    img = Image.fromarray(
        (attn_2d * 255 / max(attn_2d.max(), 1e-6)).astype(np.uint8)
    )
    img = img.resize((target_w, target_h), Image.BILINEAR)
    return np.asarray(img).astype(np.float32) / 255.0


# =============================================================================
# Panel 1: Slot attention overlays on representative frames
# =============================================================================
def plot_attention_overlays(
    frames_np: np.ndarray,
    attention: np.ndarray,         # (T, K, N)  patch-normalized (sum_n=1)
    spatial_size,
    save_path: Path,
    n_show: int = 6,
):
    """Overlay each of K slot attention masks on n_show evenly-spaced frames."""
    T = frames_np.shape[0]
    H, W = frames_np.shape[1:3]
    K = attention.shape[1]
    Hp, Wp = (
        spatial_size if isinstance(spatial_size, (tuple, list))
        else (spatial_size, spatial_size)
    )

    frame_idxs = np.linspace(0, T - 1, n_show, dtype=int)

    fig, axes = plt.subplots(K, n_show, figsize=(2.5 * n_show, 1.7 * K))
    if K == 1:
        axes = axes[None, :]
    if n_show == 1:
        axes = axes[:, None]

    for col, t in enumerate(frame_idxs):
        for k in range(K):
            ax = axes[k, col]
            ax.imshow(frames_np[t])
            attn = attention[t, k].reshape(Hp, Wp)
            heat = _attention_to_heatmap(attn, H, W)
            ax.imshow(heat, cmap="Reds", alpha=0.55)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(
                    f"slot {k}", rotation=0, ha="right", va="center", fontsize=8
                )
            ax.set_title(f"t={t}", fontsize=7)

    fig.suptitle(
        "Slot attention overlays (red = high attention)\n"
        "GOOD: each slot consistently highlights ONE coherent object across frames\n"
        "BAD : slot attention is diffuse / fixed spatial region / never matches any object",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_per_slot_soft_attention(
    frames_np: np.ndarray,
    attention_norm: np.ndarray,
    spatial_size,
    save_path: Path,
    frame_idx: int | None = None,
    alpha: float = 0.6,
    cmap: str = "inferno",
    save_per_slot_dir: Path | None = None,
):
    """
    Per-slot soft attention maps on a single frame (no argmax).

    Uses ``attention_normalized``: each slot's weights sum to 1 over patches.
    """
    T = frames_np.shape[0]
    H, W = frames_np.shape[1:3]
    K = attention_norm.shape[1]
    Hp, Wp = (
        spatial_size if isinstance(spatial_size, (tuple, list))
        else (spatial_size, spatial_size)
    )

    if frame_idx is None:
        # Frame with strongest total soft attention (any slot)
        frame_idx = int(attention_norm.sum(axis=(1, 2)).argmax())
    frame_idx = int(np.clip(frame_idx, 0, T - 1))

    frame = frames_np[frame_idx]
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    ncols = min(4, K)
    nrows = int(np.ceil(K / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows))
    axes = np.atleast_2d(axes)
    last_im = None

    for k in range(K):
        r, c = divmod(k, ncols)
        ax = axes[r, c]
        attn = attention_norm[frame_idx, k].reshape(Hp, Wp)
        heat = _attention_to_heatmap(attn, H, W)
        ax.imshow(frame)
        last_im = ax.imshow(heat, cmap=cmap, alpha=alpha, vmin=0.0, vmax=1.0)
        peak = float(attn.max())
        ent = float(-(attn * np.log(attn + 1e-8)).sum())
        ax.set_title(f"slot {k}  peak={peak:.3f}  H={ent:.2f}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    for k in range(K, nrows * ncols):
        r, c = divmod(k, ncols)
        axes[r, c].axis("off")

    if last_im is not None:
        fig.colorbar(last_im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02,
                   label="soft attention (patch-norm)")

    fig.suptitle(
        f"Per-slot soft attention  (attention_normalized, t={frame_idx})\n"
        f"No argmax — continuous heatmap per slot",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    if save_per_slot_dir is not None:
        save_per_slot_dir.mkdir(parents=True, exist_ok=True)
        for k in range(K):
            fig_k, ax_k = plt.subplots(1, 1, figsize=(4.5, 4.5))
            attn = attention_norm[frame_idx, k].reshape(Hp, Wp)
            heat = _attention_to_heatmap(attn, H, W)
            ax_k.imshow(frame)
            im_k = ax_k.imshow(heat, cmap=cmap, alpha=alpha, vmin=0.0, vmax=1.0)
            ax_k.set_title(f"slot {k}  t={frame_idx}", fontsize=10)
            ax_k.set_xticks([])
            ax_k.set_yticks([])
            fig_k.colorbar(im_k, ax=ax_k, fraction=0.046, pad=0.04)
            fig_k.savefig(
                save_per_slot_dir / f"slot_{k:02d}_soft_attention.png",
                dpi=120, bbox_inches="tight",
            )
            plt.close(fig_k)


# =============================================================================
# Panel 3: Slot argmax segmentation (slot-competitive attention)
# =============================================================================
def plot_segmentation(
    frames_np: np.ndarray,
    attention_competitive: np.ndarray,  # (T, K, N)  slot-competitive (sum_k=1)
    spatial_size,
    save_path: Path,
    n_show: int = 6,
):
    """Show argmax-over-slots assignment as a colored map alongside each frame."""
    T = frames_np.shape[0]
    H, W = frames_np.shape[1:3]
    K = attention_competitive.shape[1]
    Hp, Wp = (
        spatial_size if isinstance(spatial_size, (tuple, list))
        else (spatial_size, spatial_size)
    )

    palette = SLOT_COLORS
    if K > len(palette):
        palette = np.concatenate(
            [palette, np.random.rand(K - len(palette), 3)], axis=0
        )

    frame_idxs = np.linspace(0, T - 1, n_show, dtype=int)

    fig, axes = plt.subplots(3, n_show, figsize=(2.5 * n_show, 7))

    for col, t in enumerate(frame_idxs):
        # Original frame
        axes[0, col].imshow(frames_np[t])
        axes[0, col].set_title(f"t={t}", fontsize=8)
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        # Compute slot assignment
        attn_t = attention_competitive[t].reshape(K, Hp, Wp)
        slot_id = attn_t.argmax(axis=0)  # (Hp, Wp)

        # Build colored segmentation
        seg = palette[slot_id]  # (Hp, Wp, 3)
        seg_img = Image.fromarray((seg * 255).astype(np.uint8))
        seg_img = seg_img.resize((W, H), Image.NEAREST)
        seg_arr = np.asarray(seg_img)

        axes[1, col].imshow(seg_arr)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

        # Overlay
        overlay = (frames_np[t].astype(np.float32) * 0.5
                   + seg_arr.astype(np.float32) * 0.5).astype(np.uint8)
        axes[2, col].imshow(overlay)
        axes[2, col].set_xticks([])
        axes[2, col].set_yticks([])

    axes[0, 0].set_ylabel("frame", fontsize=9)
    axes[1, 0].set_ylabel("slot argmax\n(color = slot id)", fontsize=9)
    axes[2, 0].set_ylabel("overlay", fontsize=9)

    # Color legend
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=palette[k]) for k in range(K)
    ]
    fig.legend(
        legend_handles,
        [f"slot {k}" for k in range(K)],
        loc="lower center",
        ncol=min(K, 11),
        fontsize=8,
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.suptitle(
        "Slot argmax segmentation across frames\n"
        "GOOD: each colored region consistently corresponds to one object across frames\n"
        "BAD : colors are spatially fixed regardless of content (= spatial-bin failure)",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Panel 3: Slot identity-collapse check
# =============================================================================
def plot_slot_identity(slots: np.ndarray, save_path: Path):
    """Plot per-slot consecutive-frame cosine similarity over time + summary."""
    T, K, D = slots.shape
    norms = np.linalg.norm(slots, axis=-1, keepdims=True) + 1e-8
    s_n = slots / norms
    cos_seq = (s_n[:-1] * s_n[1:]).sum(axis=-1)  # (T-1, K)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Left: per-slot trajectory
    ax = axes[0]
    for k in range(K):
        ax.plot(np.arange(T - 1), cos_seq[:, k], alpha=0.7, label=f"slot {k}")
    ax.axhline(0.99, color="red", linestyle="--", linewidth=0.8,
               label="0.99 (collapse threshold)")
    ax.axhline(0.7, color="green", linestyle="--", linewidth=0.8,
               label="0.7 (healthy lower bound)")
    ax.set_xlabel("frame")
    ax.set_ylabel("cos(slot_t, slot_{t+1})")
    ax.set_ylim(-0.1, 1.05)
    ax.set_title("Per-slot consecutive-frame cosine similarity\n"
                 "HEALTHY: 0.7-0.97 (slots evolve as scene evolves)\n"
                 "COLLAPSED: ≥ 0.99 (slots are near-constant = SA failure)")
    ax.legend(fontsize=6, ncol=2, loc="lower right")
    ax.grid(alpha=0.3)

    # Right: histogram
    ax = axes[1]
    per_slot_means = cos_seq.mean(axis=0)
    ax.bar(np.arange(K), per_slot_means, color=SLOT_COLORS[:K])
    ax.axhline(0.99, color="red", linestyle="--", label="collapse")
    ax.axhline(0.7, color="green", linestyle="--", label="healthy lower")
    ax.set_xlabel("slot k")
    ax.set_ylabel("mean cos over time")
    ax.set_xticks(np.arange(K))
    ax.set_ylim(0.0, 1.05)
    overall = per_slot_means.mean()
    status = (
        "SEVERE COLLAPSE" if overall > 0.99
        else "weak collapse" if overall > 0.97
        else "HEALTHY" if overall > 0.5
        else "noise / not converged"
    )
    ax.set_title(
        f"Per-slot mean cos | overall = {overall:.4f}\nstatus: {status}"
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Panel 4: Reconstruction error per patch
# =============================================================================
def plot_reconstruction_error(
    rec_pred: np.ndarray,            # (T, N, D_v)
    rec_target: np.ndarray,          # (T, N, D_v)
    spatial_size,
    save_path: Path,
    n_show: int = 6,
):
    """Per-patch MSE error heatmap, averaged across feature dim."""
    T, N, _ = rec_pred.shape
    Hp, Wp = (
        spatial_size if isinstance(spatial_size, (tuple, list))
        else (spatial_size, spatial_size)
    )

    err = ((rec_pred - rec_target) ** 2).mean(axis=-1)  # (T, N)
    err_max = float(err.max()) + 1e-6

    frame_idxs = np.linspace(0, T - 1, n_show, dtype=int)
    fig, axes = plt.subplots(1, n_show, figsize=(2.5 * n_show, 2.5))
    if n_show == 1:
        axes = [axes]

    for col, t in enumerate(frame_idxs):
        ax = axes[col]
        e_map = err[t].reshape(Hp, Wp)
        im = ax.imshow(e_map, cmap="hot", vmin=0, vmax=err_max)
        ax.set_title(f"t={t}\nMSE={err[t].mean():.3f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    fig.suptitle(
        "Per-patch reconstruction error (averaged over feature dim)\n"
        "GOOD: error is roughly uniform across the frame\n"
        "BAD : strong fixed spatial pattern (= decoder learned position-only "
        "shortcut, slots are bypassed)",
        fontsize=10,
    )
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Stage 2 panels
# =============================================================================
def plot_presence_curves(
    p_visible: np.ndarray,
    p_exist: np.ndarray | None,
    save_path: Path,
):
    """Per-slot presence probabilities over time."""
    T, K = p_visible.shape
    fig, axes = plt.subplots(2 if p_exist is not None else 1, 1,
                             figsize=(12, 4 if p_exist is not None else 3),
                             sharex=True)
    if p_exist is None:
        axes = [axes]

    ax = axes[0]
    for k in range(K):
        ax.plot(np.arange(T), p_visible[:, k], alpha=0.75, label=f"slot {k}")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="0.5")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("p_visible")
    ax.set_title("Predicted visibility per slot over time")
    ax.legend(fontsize=6, ncol=2, loc="upper right")
    ax.grid(alpha=0.3)

    if p_exist is not None:
        ax = axes[1]
        for k in range(K):
            ax.plot(np.arange(T), p_exist[:, k], alpha=0.75, label=f"slot {k}")
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("p_exist")
        ax.set_xlabel("frame")
        ax.set_title("Predicted existence per slot over time")
        ax.legend(fontsize=6, ncol=2, loc="upper right")
        ax.grid(alpha=0.3)
    else:
        axes[0].set_xlabel("frame")

    fig.suptitle(
        "Stage 2 presence estimates\n"
        "GOOD: slots turn on/off with object visibility; BAD: all slots stuck near 0 or 1",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_centroid_trails(
    frames_np: np.ndarray,
    centroids: np.ndarray,
    p_visible: np.ndarray | None,
    save_path: Path,
    n_show: int = 6,
    vis_threshold: float = 0.5,
):
    """Overlay slot centroid trajectories on evenly-spaced frames."""
    T = frames_np.shape[0]
    H, W = frames_np.shape[1:3]
    K = centroids.shape[1]
    frame_idxs = np.linspace(0, T - 1, n_show, dtype=int)

    fig, axes = plt.subplots(1, n_show, figsize=(2.5 * n_show, 2.8))
    if n_show == 1:
        axes = [axes]

    for col, t in enumerate(frame_idxs):
        ax = axes[col]
        ax.imshow(frames_np[t])
        for k in range(K):
            if p_visible is not None and p_visible[t, k] < vis_threshold:
                continue
            cx, cy = centroids[t, k]
            ax.plot(cx * W, cy * H, "o", color=SLOT_COLORS[k % len(SLOT_COLORS)],
                    markersize=5, markeredgecolor="white", markeredgewidth=0.4)
            if t > 0:
                trail = centroids[: t + 1, k]
                if p_visible is not None:
                    mask = p_visible[: t + 1, k] >= vis_threshold
                    trail = trail[mask]
                if len(trail) >= 2:
                    ax.plot(trail[:, 0] * W, trail[:, 1] * H, "-",
                            color=SLOT_COLORS[k % len(SLOT_COLORS)], alpha=0.6, linewidth=1)
        ax.set_title(f"t={t}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Attention centroids in normalized patch coords (trails = motion history)\n"
        "GOOD: centroids track moving objects; BAD: fixed spatial anchors",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_state_comparison(
    traj: np.ndarray,
    persistent: np.ndarray | None,
    save_path: Path,
):
    """Compare consecutive-frame cosine for raw traj vs memory-persistent states."""
    traj_stats = measure_slot_identity_collapse(traj)
    fig, axes = plt.subplots(1, 2 if persistent is not None else 1, figsize=(12, 4))
    if persistent is None:
        axes = [axes]

    ax = axes[0]
    K = traj.shape[1]
    ax.bar(np.arange(K), traj_stats["per_slot_means"], color=SLOT_COLORS[:K])
    ax.axhline(0.99, color="red", linestyle="--", label="collapse")
    ax.set_title(f"raw traj | mean cos = {traj_stats['mean_consecutive_cos']:.4f}")
    ax.set_xlabel("slot k")
    ax.set_ylabel("mean cos(state_t, state_{t+1})")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    if persistent is not None:
        pers_stats = measure_slot_identity_collapse(persistent)
        ax = axes[1]
        ax.bar(np.arange(K), pers_stats["per_slot_means"], color=SLOT_COLORS[:K])
        ax.axhline(0.99, color="red", linestyle="--", label="collapse")
        ax.set_title(
            f"memory-persistent | mean cos = {pers_stats['mean_consecutive_cos']:.4f}"
        )
        ax.set_xlabel("slot k")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Trajectory state temporal stability (Stage 2)\n"
        "Memory should keep occluded slots stable (higher cos during gaps)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Slot identity-collapse measurement (for aggregation)
# =============================================================================
def measure_slot_identity_collapse(slots: np.ndarray) -> dict:
    """Compute per-slot inter-frame cosine similarity statistics."""
    T, K, D = slots.shape
    norms = np.linalg.norm(slots, axis=-1, keepdims=True) + 1e-8
    s_n = slots / norms

    cos_per_slot = []
    for k in range(K):
        sims = (s_n[:-1, k] * s_n[1:, k]).sum(axis=-1)
        cos_per_slot.append(sims.mean())
    cos_per_slot = np.array(cos_per_slot)

    return {
        "mean_consecutive_cos": float(cos_per_slot.mean()),
        "std_consecutive_cos": float(cos_per_slot.std()),
        "min_consecutive_cos": float(cos_per_slot.min()),
        "max_consecutive_cos": float(cos_per_slot.max()),
        "per_slot_means": cos_per_slot.tolist(),
    }


# =============================================================================
# Main
# =============================================================================
def find_videos(video_dir: Path, n: int, video_ids=None):
    if video_ids:
        out = []
        for vid in video_ids:
            for ext in (".mp4", ".avi", ".mkv", ".webm"):
                for cand in (vid, f"v_{vid}"):
                    p = video_dir / f"{cand}{ext}"
                    if p.exists():
                        out.append((vid, p))
                        break
        return out
    candidates = []
    for ext in (".mp4", ".avi", ".mkv"):
        candidates.extend(sorted(video_dir.glob(f"*{ext}")))
    if len(candidates) == 0:
        raise FileNotFoundError(f"No videos found in {video_dir}")
    selected = candidates[:n]
    return [(p.stem, p) for p in selected]


def _write_stage2_summary(f, stage2: dict, cfg, spatial_size: int = 27):
    p_vis = stage2.get("p_visible")
    p_exist = stage2.get("p_exist")
    traj = stage2.get("traj")
    persistent = stage2.get("persistent")

    f.write("\n=== Stage 2 trajectory state ===\n")
    if traj is not None:
        ts = measure_slot_identity_collapse(traj)
        f.write(f"  raw traj mean consecutive cos: {ts['mean_consecutive_cos']:.4f}\n")
    if persistent is not None:
        ps = measure_slot_identity_collapse(persistent)
        f.write(f"  persistent mean consecutive cos: {ps['mean_consecutive_cos']:.4f}\n")

    f.write("\n=== Stage 2 presence ===\n")
    if p_vis is not None:
        f.write(f"  p_visible mean: {float(p_vis.mean()):.4f}\n")
        f.write(f"  p_visible > 0.5 ratio: {float((p_vis > 0.5).mean()):.4f}\n")
    if p_exist is not None:
        f.write(f"  p_exist mean: {float(p_exist.mean()):.4f}\n")
        f.write(f"  p_exist > 0.5 ratio: {float((p_exist > 0.5).mean()):.4f}\n")

    presence_cfg = cfg.get("presence", {}) if hasattr(cfg, "get") else {}
    tau_v = presence_cfg.get("tau_visible", 5.0)
    tau_e = presence_cfg.get("tau_exist", 3.0)
    obs = stage2.get("observation")
    if obs is not None:
        entropy = obs[..., 7]
        peak = obs[..., 6]
        n_patches = spatial_size ** 2
        conf = (1 - entropy) * (peak * n_patches)
        f.write(f"\n=== Pseudo-label tiers (tau_v={tau_v}, tau_e={tau_e}) ===\n")
        f.write(f"  high (visible): {(conf > tau_v).mean():.4f}\n")
        f.write(f"  mid (exist only): {((conf > tau_e) & (conf <= tau_v)).mean():.4f}\n")
        f.write(f"  low (absent): {(conf <= tau_e).mean():.4f}\n")

    if stage2.get("reid_events") is not None:
        f.write("\n=== Memory re-ID events ===\n")
        f.write(f"  total reid_events: {int(stage2['reid_events'].sum())}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", type=int, choices=[1, 2], default=1,
        help="1: Stage-1 SlotVideoEncoder ckpt; 2: Stage-2 LightningModule ckpt",
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Path to checkpoint (best.ckpt)")
    parser.add_argument("--config", required=True,
                        help="Stage 1: configs/slotnarrative_stage1.yaml; "
                             "Stage 2: configs/stage2_real_video.yaml")
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_videos", type=int, default=5)
    parser.add_argument("--num_frames", type=int, default=24,
                        help="Number of frames to sample per video for visualization "
                             "(uniform sampling). Defaults to 24 for readable plots; "
                             "use 100 to mirror Stage-2 setting.")
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--video_ids", nargs="+", default=None,
                        help="Specific video ids to visualize (without extension)")
    parser.add_argument(
        "--no_argmax", action="store_true",
        help="Skip slot argmax segmentation (panel uses competitive attention)",
    )
    parser.add_argument(
        "--soft_frame", type=int, default=None,
        help="Frame index for per-slot soft attention (default: auto)",
    )
    parser.add_argument(
        "--per_slot_files", action="store_true",
        help="Also save slot_00_soft_attention.png … per slot under soft_slots/",
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == 1:
        model, cfg = _load_stage1_encoder(args.config, args.checkpoint, device)
        stage2_module = None
    else:
        model = None
        stage2_module, cfg = _load_stage2_module(args.config, args.checkpoint, device)
        logging.info(
            f"  presence={stage2_module.enable_presence} "
            f"memory={stage2_module.enable_memory} "
            f"memory_phase={getattr(stage2_module, 'memory_phase', 'n/a')}"
        )

    video_paths = find_videos(Path(args.video_dir), args.num_videos, args.video_ids)
    logging.info(f"Stage {args.stage}: will visualize {len(video_paths)} videos")

    all_collapse_stats = []
    all_traj_collapse_stats = []

    for vid_id, vid_path in video_paths:
        logging.info(f"=== Processing {vid_id} ({vid_path}) ===")
        vid_out = out_dir / vid_id
        vid_out.mkdir(parents=True, exist_ok=True)

        try:
            frames_raw = load_video_vcg(
                str(vid_path),
                num_frames=args.num_frames,
                image_size=args.image_size,
            )  # (T, H, W, 3)
        except Exception as e:
            logging.warning(f"  failed to load: {e}")
            continue

        frames_norm = _normalize_video(frames_raw).to(device)

        stage2_np = {}
        with torch.inference_mode():
            if args.stage == 1:
                outputs = model(
                    frames_norm,
                    return_features=True,
                    return_reconstruction=True,
                )
            else:
                s2 = _run_stage2_forward(stage2_module, frames_norm)
                outputs = s2["encoder_outputs"]
                stage2_np = {
                    "traj": _np_batch0(s2["traj"]),
                    "centroids": _np_batch0(s2["centroids"]),
                    "p_visible": _np_batch0(s2.get("p_visible")),
                    "p_exist": _np_batch0(s2.get("p_exist")),
                    "persistent": _np_batch0(s2.get("persistent")),
                    "reid_events": _np_batch0(s2.get("reid_events")),
                    "observation": _np_batch0(s2["observation"]),
                }

        slots = _np_batch0(outputs["slots"])
        attention = _np_batch0(outputs["attention"])
        attention_norm = _np_batch0(outputs["attention_normalized"])
        rec_pred = _np_batch0(outputs.get("reconstruction"))
        rec_target = _np_batch0(outputs.get("reconstruction_target"))

        # Spatial dims: encoder.num_patches → Hp = Wp = sqrt
        N = attention.shape[-1]
        Hp = Wp = int(round(N ** 0.5))
        if Hp * Wp != N:
            logging.warning(
                f"  num_patches={N} is not a perfect square; falling back to (1, N)"
            )
            Hp, Wp = 1, N

        # Stats
        collapse_stats = measure_slot_identity_collapse(slots)
        collapse_stats["video_id"] = vid_id
        all_collapse_stats.append(collapse_stats)
        logging.info(
            f"  slot identity-collapse: mean cos = "
            f"{collapse_stats['mean_consecutive_cos']:.4f} "
            f"± {collapse_stats['std_consecutive_cos']:.4f}"
        )

        frames_for_plot = frames_raw.astype(np.uint8)

        logging.info("  plotting attention overlays...")
        plot_attention_overlays(
            frames_for_plot, attention_norm, (Hp, Wp),
            vid_out / "1_attention_overlays.png",
        )

        logging.info("  plotting per-slot soft attention (attention_normalized)...")
        per_slot_dir = vid_out / "soft_slots" if args.per_slot_files else None
        plot_per_slot_soft_attention(
            frames_for_plot, attention_norm, (Hp, Wp),
            vid_out / "2_per_slot_soft_attention.png",
            frame_idx=args.soft_frame,
            save_per_slot_dir=per_slot_dir,
        )

        if not args.no_argmax:
            logging.info("  plotting slot argmax segmentation (attention)...")
            plot_segmentation(
                frames_for_plot, attention, (Hp, Wp),
                vid_out / "2b_slot_argmax_segmentation.png",
            )

        logging.info("  plotting slot identity...")
        plot_slot_identity(slots, vid_out / "3_slot_identity.png")

        if rec_pred is not None and rec_target is not None:
            logging.info("  plotting reconstruction error...")
            plot_reconstruction_error(
                rec_pred, rec_target, (Hp, Wp),
                vid_out / "4_reconstruction_error.png",
            )

        if args.stage == 2 and stage2_np:
            if stage2_np.get("p_visible") is not None:
                logging.info("  plotting presence curves...")
                plot_presence_curves(
                    stage2_np["p_visible"],
                    stage2_np.get("p_exist"),
                    vid_out / "5_presence_curves.png",
                )
            if stage2_np.get("traj") is not None:
                logging.info("  plotting trajectory state identity...")
                plot_slot_identity(
                    stage2_np["traj"], vid_out / "6_traj_state_identity.png",
                )
            if stage2_np.get("centroids") is not None:
                logging.info("  plotting centroid trails...")
                plot_centroid_trails(
                    frames_for_plot,
                    stage2_np["centroids"],
                    stage2_np.get("p_visible"),
                    vid_out / "7_centroid_trails.png",
                )
            if stage2_np.get("traj") is not None:
                logging.info("  plotting traj vs persistent states...")
                plot_state_comparison(
                    stage2_np["traj"],
                    stage2_np.get("persistent"),
                    vid_out / "8_traj_vs_persistent.png",
                )
                traj_stats = measure_slot_identity_collapse(stage2_np["traj"])
                traj_stats["video_id"] = vid_id
                all_traj_collapse_stats.append(traj_stats)
                logging.info(
                    f"  traj state collapse: mean cos = "
                    f"{traj_stats['mean_consecutive_cos']:.4f}"
                )

        # Per-video summary
        with open(vid_out / "summary.txt", "w") as f:
            f.write(f"Stage: {args.stage}\n")
            f.write(f"Video: {vid_id}\n")
            f.write(f"Frames: {slots.shape[0]}, Slots: {slots.shape[1]}, "
                    f"slot_dim: {slots.shape[2]}\n")

            f.write(f"\n=== Slot identity-collapse ===\n")
            f.write(
                f"  mean consecutive cos: "
                f"{collapse_stats['mean_consecutive_cos']:.4f}\n"
            )
            f.write(f"  std: {collapse_stats['std_consecutive_cos']:.4f}\n")
            f.write(f"  min: {collapse_stats['min_consecutive_cos']:.4f}\n")
            f.write(f"  max: {collapse_stats['max_consecutive_cos']:.4f}\n")
            f.write(
                f"  per-slot: "
                f"{[f'{x:.4f}' for x in collapse_stats['per_slot_means']]}\n"
            )

            # Slot mass distribution (how many patches each slot claims)
            f.write(f"\n=== Slot mass distribution (slot-competitive) ===\n")
            mass = attention.sum(axis=-1)  # (T, K)
            mean_mass = mass.mean(axis=0)
            target = N / slots.shape[1]
            f.write(f"  target (N/K): {target:.1f}\n")
            f.write(f"  per-slot mean mass: "
                    f"{[f'{x:.1f}' for x in mean_mass.tolist()]}\n")
            ratio = mean_mass / target
            f.write(f"  per-slot mass ratio (1.0 = balanced): "
                    f"{[f'{x:.2f}' for x in ratio.tolist()]}\n")
            n_dead = int((ratio < 0.05).sum())
            n_dom = int((ratio > 3.0).sum())
            f.write(f"  dead slots (mass ratio < 0.05): {n_dead}\n")
            f.write(f"  dominant slots (mass ratio > 3.0): {n_dom}\n")

            # Reconstruction
            if rec_pred is not None and rec_target is not None:
                err = ((rec_pred - rec_target) ** 2).mean()
                f.write(f"\n=== Reconstruction quality ===\n")
                f.write(f"  total MSE: {float(err):.4f}\n")
                err_per_t = ((rec_pred - rec_target) ** 2).mean(axis=(1, 2))
                f.write(f"  per-frame MSE range: "
                        f"[{float(err_per_t.min()):.4f}, "
                        f"{float(err_per_t.max()):.4f}]\n")

            if args.stage == 2:
                spatial_sz = (
                    stage2_module.spatial_size if stage2_module is not None else 27
                )
                _write_stage2_summary(f, stage2_np, cfg, spatial_size=spatial_sz)

    # Aggregate report
    if all_collapse_stats:
        all_means = [s["mean_consecutive_cos"] for s in all_collapse_stats]
        agg_name = f"stage{args.stage}_aggregate.txt"
        with open(out_dir / agg_name, "w") as f:
            f.write(f"Stage {args.stage} — Slot identity-collapse aggregate\n")
            f.write("=" * 55 + "\n")
            f.write(f"Videos analyzed: {len(all_means)}\n")
            f.write(f"Per-video mean consecutive-frame cos:\n")
            f.write(f"  mean across videos: {np.mean(all_means):.6f}\n")
            f.write(f"  std across videos:  {np.std(all_means):.6f}\n")
            f.write(f"  min: {np.min(all_means):.6f}\n")
            f.write(f"  max: {np.max(all_means):.6f}\n\n")
            f.write("Interpretation:\n")
            f.write("  > 0.99   →  SEVERE collapse (SA failed; slots are near-constant)\n")
            f.write("  0.97-0.99 → weak collapse (acceptable but suspicious)\n")
            f.write("  0.7-0.97 → HEALTHY (slots evolve as scene evolves)\n")
            f.write("  < 0.5    →  noise (SA didn't converge at all)\n\n")
            f.write("Per-video values:\n")
            for s in all_collapse_stats:
                f.write(f"  {s['video_id']}: "
                        f"{s['mean_consecutive_cos']:.6f}\n")

            if all_traj_collapse_stats:
                f.write("\nStage 2 — Trajectory state consecutive cos:\n")
                for s in all_traj_collapse_stats:
                    f.write(f"  {s['video_id']}: "
                            f"{s['mean_consecutive_cos']:.6f}\n")

        overall = np.mean(all_means)
        verdict = (
            "SEVERE COLLAPSE" if overall > 0.99
            else "weak collapse" if overall > 0.97
            else "HEALTHY" if overall > 0.5
            else "noise / not converged"
        )
        logging.info("=" * 60)
        logging.info(
            f"AGGREGATE: slot identity-collapse mean cos = {overall:.6f}"
        )
        logging.info(f"           verdict: {verdict}")
        logging.info("=" * 60)

    logging.info(f"All outputs written to {out_dir}")


if __name__ == "__main__":
    main()