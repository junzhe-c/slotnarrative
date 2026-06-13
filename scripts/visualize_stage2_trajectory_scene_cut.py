"""
Stage 2 slot trajectory visualization — scene-cut vs continuous shots
=====================================================================

Compares trajectory behavior across hard cuts vs within the same shot:
  - cos(traj_t, traj_{t+1}) at cut transitions vs continuous transitions
  - attention centroids drawn per shot (no cross-cut trails)
  - optional 2D PCA of traj states colored by shot index

IMPORTANT: Passes ``scene_cut_mask`` into the frozen SA encoder (same as training).
Without it, recurrent slot state leaks across cuts and trajectories are misleading.

Usage:
    python scripts/visualize_stage2_trajectory_scene_cut.py \\
        --checkpoint outputs/stage2_real/checkpoints/last.ckpt \\
        --config configs/stage2_real_video.yaml \\
        --video_dir /path/to/activitynet_videos \\
        --output_dir outputs/stage2_traj_scene_cut \\
        --num_frames 100

    # Prefer videos with many cuts (from prior scan manifest)
    python scripts/visualize_stage2_trajectory_scene_cut.py \\
        ... \\
        --select_high_scene_cuts --num_videos 3 --scene_cut_scan_pool 200

    # Bucket by cut_rate (low / mid / high) and aggregate metrics:
    python scripts/analyze_stage2_traj_cut_rate_buckets.py \\
        --checkpoint ... --config ... --video_dir ... \\
        --output_dir outputs/stage2_traj_bucket_scan \\
        --scan_pool 400 --per_bucket 4
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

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

from data.video_chatgpt_dataset import compute_scene_cut_mask, load_video as load_video_vcg
from visualize_stage1 import (
    SLOT_COLORS,
    _load_stage2_module,
    _normalize_video,
    _np_batch0,
    measure_slot_identity_collapse,
)
from visualize_stage1_slot_grid import (
    add_scene_cut_selection_args,
    resolve_visualization_videos,
    scene_cut_settings_from_config,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def shot_segments(cut_mask: np.ndarray, num_frames: int) -> list[tuple[int, int]]:
    """Return inclusive [start, end] frame ranges between scene cuts.

    ``cut_mask[t]==True`` means a cut between frame ``t`` and ``t+1``.
    """
    cuts = [int(i) for i in np.flatnonzero(cut_mask)]
    segments: list[tuple[int, int]] = []
    start = 0
    for c in cuts:
        end = c
        if end >= start:
            segments.append((start, end))
        start = c + 1
    if start <= num_frames - 1:
        segments.append((start, num_frames - 1))
    return segments


def consecutive_cos(traj: np.ndarray) -> np.ndarray:
    """(T, K, D) -> (T-1, K) cosine between consecutive trajectory states."""
    norms = np.linalg.norm(traj, axis=-1, keepdims=True) + 1e-8
    s_n = traj / norms
    return (s_n[:-1] * s_n[1:]).sum(axis=-1)


@torch.inference_mode()
def run_stage2_with_scene_cut(
    module,
    frames_norm: torch.Tensor,
    scene_cut_mask: torch.Tensor,
) -> dict:
    """Full Stage-2 pipeline with scene-cut-aware SA encoder + memory."""
    outputs = module.model(
        frames_norm,
        return_features=True,
        return_reconstruction=False,
        scene_cut_mask=scene_cut_mask,
    )
    attention = outputs["attention"]
    attn_for_obs = outputs.get("attention_normalized", attention)
    vision_features = outputs.get("vision_features")

    obs_in = attn_for_obs.detach()
    vf = vision_features.detach() if vision_features is not None else None
    observation = module.obs_extractor(
        obs_in, vf, attention_slot_normalized=attention.detach(),
    )
    traj = module.trajectory_encoder(observation)

    result = {
        "traj": traj,
        "centroids": module.obs_extractor.get_centroids(observation),
        "slots": outputs["slots"],
    }

    if module.enable_presence:
        spatial_stats = module.obs_extractor.get_spatial_stats(observation)
        presence_out = module.presence_estimator(
            outputs["slots"], spatial_stats.detach(),
        )
        result["p_visible"] = presence_out["p_visible"]
        if module.enable_memory:
            cut_b = scene_cut_mask
            if module.memory_phase == "A":
                result["persistent"] = module.memory(
                    traj, presence_out["p_visible"],
                )
            else:
                mem_out = module.memory(
                    states=traj,
                    slots=outputs["slots"],
                    p_visible=presence_out["p_visible"],
                    centroids=result["centroids"],
                    p_exist=presence_out.get("p_exist"),
                    observations=observation,
                    attention=obs_in,
                    vision_features=vf,
                    scene_cut_mask=cut_b,
                )
                result["persistent"] = mem_out["persistent_states"]
    return result


def plot_cos_cut_vs_continuous(
    cos_seq: np.ndarray,
    cut_mask: np.ndarray,
    save_path: Path,
    title_suffix: str = "",
):
    """Timeline + histogram: traj cos at cut vs continuous frame pairs."""
    Tm1, K = cos_seq.shape
    is_cut = cut_mask[:Tm1].astype(bool)
    cont = ~is_cut

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # (0,0) per-slot cos over time, cut pairs highlighted
    ax = axes[0, 0]
    x = np.arange(Tm1)
    for k in range(K):
        ax.plot(x, cos_seq[:, k], alpha=0.45, linewidth=0.9, color=SLOT_COLORS[k % len(SLOT_COLORS)])
    if is_cut.any():
        ax.scatter(
            x[is_cut], cos_seq[is_cut].mean(axis=1),
            c="red", s=28, zorder=5, label=f"cut pair (n={is_cut.sum()})",
            edgecolors="white", linewidths=0.3,
        )
    ax.axhline(0.99, color="gray", linestyle="--", linewidth=0.7)
    ax.set_xlabel("transition index t → t+1")
    ax.set_ylabel("cos(traj_t, traj_{t+1})")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Per-slot consecutive cos (red = scene cut)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (0,1) pooled per transition (mean over slots)
    ax = axes[0, 1]
    pooled = cos_seq.mean(axis=1)
    ax.plot(x, pooled, color="steelblue", linewidth=1.2, label="mean over slots")
    if is_cut.any():
        ax.scatter(x[is_cut], pooled[is_cut], c="red", s=36, zorder=5, label="cut")
    if cont.any():
        ax.scatter(x[cont], pooled[cont], c="limegreen", s=12, alpha=0.5, label="continuous")
    ax.set_xlabel("transition index")
    ax.set_ylabel("mean cos over slots")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    ax.set_title("Pooled transition stability")

    # (1,0) histogram cut vs continuous (all slot-pairs)
    ax = axes[1, 0]
    cut_vals = cos_seq[is_cut].ravel() if is_cut.any() else np.array([])
    cont_vals = cos_seq[cont].ravel() if cont.any() else np.array([])
    bins = np.linspace(0, 1, 26)
    if len(cont_vals):
        ax.hist(cont_vals, bins=bins, alpha=0.65, color="limegreen",
                label=f"continuous ({len(cont_vals)})", density=True)
    if len(cut_vals):
        ax.hist(cut_vals, bins=bins, alpha=0.65, color="red",
                label=f"scene cut ({len(cut_vals)})", density=True)
    ax.set_xlabel("cos(traj_t, traj_{t+1})")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    ax.set_title("Distribution: cut vs continuous transitions")

    # (1,1) boxplot summary per slot (cut vs cont means)
    ax = axes[1, 1]
    cut_per_slot = cos_seq[is_cut].mean(axis=0) if is_cut.any() else np.full(K, np.nan)
    cont_per_slot = cos_seq[cont].mean(axis=0) if cont.any() else np.full(K, np.nan)
    xp = np.arange(K)
    w = 0.35
    ax.bar(xp - w / 2, cont_per_slot, width=w, color="limegreen", label="continuous mean")
    ax.bar(xp + w / 2, cut_per_slot, width=w, color="red", label="cut mean")
    ax.set_xticks(xp)
    ax.set_xlabel("slot k")
    ax.set_ylabel("mean cos")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Per-slot mean cos by transition type")

    supt = "Stage 2 trajectory: scene-cut vs continuous"
    if title_suffix:
        supt += f"\n{title_suffix}"
    fig.suptitle(supt, fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_centroid_per_shot(
    frames_np: np.ndarray,
    centroids: np.ndarray,
    cut_mask: np.ndarray,
    save_path: Path,
    max_shots_show: int = 8,
):
    """Centroid trails within each shot only (no lines across cuts)."""
    T = frames_np.shape[0]
    H, W = frames_np.shape[1:3]
    K = centroids.shape[1]
    segments = shot_segments(cut_mask, T)

    if len(segments) > max_shots_show:
        # show longest shots + shots around cuts for diversity
        lengths = [(e - s + 1, i, s, e) for i, (s, e) in enumerate(segments)]
        lengths.sort(reverse=True)
        keep_idx = sorted({x[1] for x in lengths[:max_shots_show]})
        segments = [segments[i] for i in keep_idx]

    n = len(segments)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (s, e) in zip(axes_flat, segments):
        mid = (s + e) // 2
        ax.imshow(frames_np[mid])
        for k in range(K):
            trail = centroids[s : e + 1, k]
            if len(trail) < 2:
                cx, cy = trail[0]
                ax.plot(cx * W, cy * H, "o", color=SLOT_COLORS[k % len(SLOT_COLORS)],
                        markersize=4, markeredgecolor="white", markeredgewidth=0.3)
                continue
            ax.plot(
                trail[:, 0] * W, trail[:, 1] * H, "-",
                color=SLOT_COLORS[k % len(SLOT_COLORS)], alpha=0.75, linewidth=1.2,
            )
            ax.plot(
                trail[-1, 0] * W, trail[-1, 1] * H, "o",
                color=SLOT_COLORS[k % len(SLOT_COLORS)], markersize=5,
                markeredgecolor="white", markeredgewidth=0.3,
            )
        ax.set_title(f"shot frames {s}-{e} ({e - s + 1}f)", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes_flat[len(segments):]:
        ax.axis("off")

    fig.suptitle(
        "Centroid trails per shot (continuous within shot only)\n"
        "GOOD: smooth motion inside shot; at cuts encoder resets — expect discontinuity",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_traj_pca_by_shot(
    traj: np.ndarray,
    cut_mask: np.ndarray,
    save_path: Path,
):
    """2D PCA of trajectory states, colored by shot index."""
    T, K, D = traj.shape
    segments = shot_segments(cut_mask, T)
    shot_id = np.zeros(T, dtype=int)
    for sid, (s, e) in enumerate(segments):
        shot_id[s : e + 1] = sid

    flat = traj.reshape(T * K, D).astype(np.float64)
    flat = flat - flat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    proj = flat @ vt[:2].T  # (T*K, 2)
    proj = proj.reshape(T, K, 2)

    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.cm.tab20
    for sid, (s, e) in enumerate(segments):
        color = cmap(sid % 20)
        for k in range(K):
            pts = proj[s : e + 1, k]
            if len(pts) >= 2:
                ax.plot(pts[:, 0], pts[:, 1], "-", color=color, alpha=0.5, linewidth=0.9)
            ax.scatter(pts[:, 0], pts[:, 1], c=[color], s=12, alpha=0.8)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(
        "Trajectory PCA colored by shot\n"
        "Clusters per shot = stable within-shot identity; large jumps at cuts expected",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_scene_cut_timeline(
    frames_np: np.ndarray,
    cut_mask: np.ndarray,
    cut_scores: np.ndarray,
    save_path: Path,
    n_show: int = 20,
):
    """Filmstrip with red borders on frames after a cut."""
    T = frames_np.shape[0]
    idxs = np.linspace(0, T - 1, min(n_show, T), dtype=int)
    fig, axes = plt.subplots(2, len(idxs), figsize=(2.2 * len(idxs), 4.5))
    if len(idxs) == 1:
        axes = axes.reshape(2, 1)

    for col, t in enumerate(idxs):
        ax = axes[0, col]
        ax.imshow(frames_np[t])
        border_color = "red" if (t > 0 and cut_mask[t - 1]) else "white"
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3.0 if border_color == "red" else 0.5)
        ax.set_title(f"t={t}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[1, 0]
    if len(cut_scores):
        ax.plot(np.arange(len(cut_scores)), cut_scores, color="steelblue", linewidth=1)
        ax.axhline(
            np.median(cut_scores[cut_mask]) if cut_mask.any() else 0.35,
            color="red", linestyle="--", linewidth=0.8, label="cuts",
        )
        ax.scatter(
            np.flatnonzero(cut_mask), cut_scores[cut_mask],
            c="red", s=20, zorder=5,
        )
    ax.set_ylabel("Bhattacharyya dist")
    ax.set_xlabel("transition t → t+1")
    ax.set_title("Scene-cut detector scores")
    ax.grid(alpha=0.25)
    for col in range(1, len(idxs)):
        axes[1, col].axis("off")

    fig.suptitle("Red frame border = entered after a scene cut", fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    path: Path,
    vid_id: str,
    cut_mask: np.ndarray,
    cos_seq: np.ndarray,
    traj_stats: dict,
):
    is_cut = cut_mask.astype(bool)
    cont = ~is_cut
    cut_vals = cos_seq[is_cut].ravel() if is_cut.any() else np.array([])
    cont_vals = cos_seq[cont].ravel() if cont.any() else np.array([])

    with open(path, "w") as f:
        f.write(f"video: {vid_id}\n")
        f.write(f"frames: {cos_seq.shape[0] + 1}, slots: {cos_seq.shape[1]}\n")
        f.write(f"scene cuts: {int(is_cut.sum())} / {len(is_cut)} transitions "
                f"({is_cut.mean():.3f} rate)\n")
        f.write(f"shots: {len(shot_segments(cut_mask, cos_seq.shape[0] + 1))}\n\n")

        f.write("=== traj cos at CUT transitions (expect lower if reset works) ===\n")
        if len(cut_vals):
            f.write(f"  mean={cut_vals.mean():.4f} std={cut_vals.std():.4f} "
                    f"min={cut_vals.min():.4f} max={cut_vals.max():.4f}\n")
        else:
            f.write("  (no cuts detected)\n")

        f.write("\n=== traj cos at CONTINUOUS transitions ===\n")
        if len(cont_vals):
            f.write(f"  mean={cont_vals.mean():.4f} std={cont_vals.std():.4f} "
                    f"min={cont_vals.min():.4f} max={cont_vals.max():.4f}\n")
        else:
            f.write("  (no continuous pairs)\n")

        if len(cut_vals) and len(cont_vals):
            f.write(f"\n  delta (cont - cut) mean = {cont_vals.mean() - cut_vals.mean():.4f}\n")
            f.write("  POSITIVE delta => continuous pairs more stable (healthy)\n")

        f.write("\n=== overall traj identity (all pairs) ===\n")
        f.write(f"  mean consecutive cos: {traj_stats['mean_consecutive_cos']:.4f}\n")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Stage 2 trajectory viz: scene-cut vs continuous shots",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_videos", type=int, default=3)
    parser.add_argument("--num_frames", type=int, default=100)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--video_ids", nargs="+", default=None)
    parser.add_argument(
        "--no_pca", action="store_true",
        help="Skip trajectory PCA panel",
    )
    add_scene_cut_selection_args(parser)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_kw = scene_cut_settings_from_config(args.config)
    if args.scene_cut_threshold is not None:
        scene_kw["threshold"] = float(args.scene_cut_threshold)

    video_entries = resolve_visualization_videos(
        args, Path(args.video_dir), out_dir,
    )
    logging.info(f"Visualizing {len(video_entries)} videos -> {out_dir}")

    module, _cfg = _load_stage2_module(args.config, args.checkpoint, device)

    for vid_id, vid_path, scene_stats in video_entries:
        logging.info(f"=== {vid_id} ===")
        vid_out = out_dir / vid_id
        vid_out.mkdir(parents=True, exist_ok=True)

        try:
            frames_raw = load_video_vcg(
                str(vid_path), num_frames=args.num_frames, image_size=args.image_size,
            )
        except Exception as exc:
            logging.warning(f"  load failed: {exc}")
            continue

        cut_mask, cut_scores = compute_scene_cut_mask(frames_raw, **scene_kw)
        scene_cut_b = torch.from_numpy(cut_mask).bool().unsqueeze(0).to(device)

        frames_norm = _normalize_video(frames_raw).to(device)
        s2 = run_stage2_with_scene_cut(module, frames_norm, scene_cut_b)

        traj = _np_batch0(s2["traj"])
        centroids = _np_batch0(s2["centroids"])
        cos_seq = consecutive_cos(traj)
        traj_stats = measure_slot_identity_collapse(traj)

        title_extra = vid_id
        if scene_stats is not None:
            title_extra += (
                f" | cuts={scene_stats['num_cuts']} "
                f"rate={scene_stats['cut_rate']:.2f}"
            )

        plot_scene_cut_timeline(
            frames_raw.astype(np.uint8), cut_mask, cut_scores,
            vid_out / "1_scene_cut_timeline.png",
        )
        plot_cos_cut_vs_continuous(
            cos_seq, cut_mask, vid_out / "2_traj_cos_cut_vs_continuous.png",
            title_suffix=title_extra,
        )
        plot_centroid_per_shot(
            frames_raw.astype(np.uint8), centroids, cut_mask,
            vid_out / "3_centroid_per_shot.png",
        )
        if not args.no_pca:
            plot_traj_pca_by_shot(traj, cut_mask, vid_out / "4_traj_pca_by_shot.png")

        write_summary(
            vid_out / "summary.txt", vid_id, cut_mask, cos_seq, traj_stats,
        )
        logging.info(
            f"  cut cos mean={cos_seq[cut_mask].mean():.4f} "
            f"cont cos mean={cos_seq[~cut_mask].mean():.4f} "
            f"-> {vid_out}",
        )


if __name__ == "__main__":
    main()
