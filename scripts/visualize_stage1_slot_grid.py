"""
Stage 1 slot attention grid visualization.

Paper-style grid: each row is one frame; column 0 = original frame ($i$),
columns 1..K = per-slot gray overlays ($o_{i,k}$).

Usage:
    # Single variant (default: attention_normalized + global_percentile)
    python scripts/visualize_stage1_slot_grid.py \\
        --checkpoint outputs/stage1_8chunk/checkpoints/best.ckpt \\
        --config configs/slotnarrative_stage1.yaml \\
        --video_dir /path/to/videos \\
        --output_dir outputs/stage1_slot_grid

    # Batch stats only (no images)
    python scripts/visualize_stage1_slot_grid.py \\
        --checkpoint outputs/stage1_8chunk/checkpoints/best.ckpt \\
        --config configs/slotnarrative_stage1.yaml \\
        --video_dir /path/to/videos \\
        --output_dir outputs/stage1_slot_grid \\
        --stats_only \\
        --num_videos 100
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("DECORD_EOF_RETRY_MAX", "20480")
os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")

_ROOT = Path(__file__).parent.parent
_SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_SCRIPTS))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data.video_chatgpt_dataset import load_video as load_video_vcg
from visualize_stage1 import _load_stage1_encoder, _normalize_video, find_videos


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def denormalize_siglip(frames):
    """
    frames: [T, 3, H, W], normalized by mean=0.5, std=0.5
    return: [T, H, W, 3], range [0, 1]
    """
    frames = frames.detach().cpu()
    frames = frames * 0.5 + 0.5
    frames = frames.clamp(0, 1)
    frames = frames.permute(0, 2, 3, 1).numpy()
    return frames


def make_slot_overlay(image, mask, gray_value=0.48, gamma=0.75):
    """
    image: [H, W, 3], range [0, 1]
    mask:  [H, W], range [0, 1]
    """
    mask = np.clip(mask, 0, 1)
    mask = mask ** gamma
    mask = mask[..., None]

    gray = np.ones_like(image) * gray_value
    overlay = image * mask + gray * (1 - mask)
    return np.clip(overlay, 0, 1)


def normalize_masks_for_vis(masks, mode="global_percentile", eps=1e-6):
    """
    masks: np.ndarray [T, K, H, W]

    mode:
        "none":
            不归一化，直接用原始 mask 值。

        "frame_slot":
            每个 frame-slot 单独 min-max。适合看 slot 内部相对激活，但会严重放大噪声。

        "slot_video":
            每个 slot 在整个视频内统一 min-max。
            适合看同一个 slot 随时间是否真的持续激活。

        "global":
            整个视频所有 slot 共用一个 min-max。
            适合比较不同 slot 强弱。

        "global_percentile":
            用全局 1%/99% 分位数归一化，避免极端值影响。最推荐。
    """
    if mode == "none":
        return np.clip(masks, 0, 1)

    if mode == "frame_slot":
        mn = masks.reshape(masks.shape[0], masks.shape[1], -1).min(axis=-1)[:, :, None, None]
        mx = masks.reshape(masks.shape[0], masks.shape[1], -1).max(axis=-1)[:, :, None, None]
        return np.clip((masks - mn) / (mx - mn + eps), 0, 1)

    if mode == "slot_video":
        mn = masks.reshape(masks.shape[0], masks.shape[1], -1).min(axis=(0, 2))[None, :, None, None]
        mx = masks.reshape(masks.shape[0], masks.shape[1], -1).max(axis=(0, 2))[None, :, None, None]
        return np.clip((masks - mn) / (mx - mn + eps), 0, 1)

    if mode == "global":
        mn = masks.min()
        mx = masks.max()
        return np.clip((masks - mn) / (mx - mn + eps), 0, 1)

    if mode == "global_percentile":
        lo = np.percentile(masks, 1)
        hi = np.percentile(masks, 99)
        return np.clip((masks - lo) / (hi - lo + eps), 0, 1)

    raise ValueError(f"Unknown mask normalization mode: {mode}")


def visualize_slot_attention_grid(
    frames,
    attn_masks,
    save_path,
    num_slots_to_show=8,
    title=None,
    use_siglip_denorm=True,
    frame_indices=None,
    mask_norm_mode="global_percentile",
):
    """
    frames:
        torch.Tensor [T, 3, H, W]

    attn_masks:
        torch.Tensor [T, K, N]
        or [K, T, N], please transpose before calling if needed.

    save_path:
        output image path.
    """
    assert frames.ndim == 4, f"frames should be [T,3,H,W], got {frames.shape}"
    assert attn_masks.ndim == 3, f"attn_masks should be [T,K,N], got {attn_masks.shape}"

    if frame_indices is not None:
        frames = frames[frame_indices]
        attn_masks = attn_masks[frame_indices]

    T, _, H, W = frames.shape
    Tm, K, N = attn_masks.shape
    assert T == Tm, f"T mismatch: frames {T}, attn {Tm}"

    ph = int(math.sqrt(N))
    pw = N // ph
    assert ph * pw == N, f"N={N} is not a square patch grid"

    K_show = min(K, num_slots_to_show)

    if use_siglip_denorm:
        images = denormalize_siglip(frames)
    else:
        images = frames.detach().cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy()

    masks = attn_masks[:, :K_show].detach().float().cpu()
    masks = masks.reshape(T * K_show, 1, ph, pw)
    masks = F.interpolate(masks, size=(H, W), mode="bilinear", align_corners=False)
    masks = masks.reshape(T, K_show, H, W).numpy()
    masks = normalize_masks_for_vis(masks, mode=mask_norm_mode)

    fig, axes = plt.subplots(
        T,
        K_show + 1,
        figsize=(1.6 * (K_show + 1), 1.45 * T),
        squeeze=False,
    )

    for t in range(T):
        axes[t, 0].imshow(images[t])
        axes[t, 0].axis("off")
        if t == 0:
            axes[t, 0].set_title(r"$i$", fontsize=12)
        axes[t, 0].set_ylabel(str(t + 1), rotation=0, labelpad=12, fontsize=12)

        for k in range(K_show):
            overlay = make_slot_overlay(images[t], masks[t, k])
            axes[t, k + 1].imshow(overlay)
            axes[t, k + 1].axis("off")

            if t == 0:
                axes[t, k + 1].set_title(rf"$o_{{i,{k+1}}}$", fontsize=12)

    if title is not None:
        fig.suptitle(title, fontsize=14)

    plt.tight_layout()
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def compute_slot_centroids(attn_masks):
    """
    attn_masks: torch.Tensor [T, K, N]
    return:
        centroids: [T, K, 2], values in [0, 1], order = x,y
        mass: [T, K]
    """
    T, K, N = attn_masks.shape
    ph = int(math.sqrt(N))
    pw = N // ph

    masks = attn_masks.detach().float()
    masks = masks.reshape(T, K, ph, pw)

    ys = torch.linspace(0, 1, ph, device=masks.device)
    xs = torch.linspace(0, 1, pw, device=masks.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    mass = masks.sum(dim=(-1, -2)).clamp_min(1e-6)
    cx = (masks * xx).sum(dim=(-1, -2)) / mass
    cy = (masks * yy).sum(dim=(-1, -2)) / mass

    centroids = torch.stack([cx, cy], dim=-1)
    return centroids, mass


def compute_slot_fragmentation(attn_masks, topk_frac: float = 0.03):
    """Fragmentation metrics complementing centroid_std.

    centroid_std treats jumpy/scattered masks as "dynamic" (false positive
    for object-centric slots). To catch the "fragmented tile" failure mode
    we compute, on the mass-normalized spatial distribution per (T, K):
        mass_concentration: fraction of mass on top P% patches per frame,
            averaged over T. High => contiguous object cluster, low =>
            scattered tiles.
        spatial_dispersion: per-frame second moment of the spatial dist,
            averaged over T. Low => tight peak (object), ~0.167 => uniform,
            elevated => fragmented across the image.

    attn_masks: [T, K, N]
    Returns:
        mass_concentration: [K]
        spatial_dispersion: [K]
    """
    T, K, N = attn_masks.shape
    ph = int(math.sqrt(N))
    pw = N // ph

    masks = attn_masks.detach().float().reshape(T, K, ph, pw)

    ys = torch.linspace(0, 1, ph, device=masks.device)
    xs = torch.linspace(0, 1, pw, device=masks.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    mass = masks.sum(dim=(-1, -2)).clamp_min(1e-6)                 # (T, K)
    spatial = masks / mass.unsqueeze(-1).unsqueeze(-1)             # (T, K, ph, pw)

    k_top = max(1, int(round(N * float(topk_frac))))
    flat = spatial.flatten(-2)                                     # (T, K, N)
    topk_vals, _ = flat.topk(k_top, dim=-1)
    conc_per_frame = topk_vals.sum(dim=-1)                         # (T, K)

    cx = (spatial * xx).sum(dim=(-1, -2))
    cy = (spatial * yy).sum(dim=(-1, -2))
    diff_x = xx[None, None] - cx[..., None, None]
    diff_y = yy[None, None] - cy[..., None, None]
    disp_per_frame = (spatial * (diff_x.pow(2) + diff_y.pow(2))).sum(dim=(-1, -2))

    return (
        conc_per_frame.mean(dim=0).cpu().numpy(),
        disp_per_frame.mean(dim=0).cpu().numpy(),
    )


def collect_slot_position_stats(attn_masks, attn_key="attention"):
    """Return per-slot stats for one video."""
    centroids, mass = compute_slot_centroids(attn_masks)
    centroid_std = centroids.std(dim=0).norm(dim=-1).cpu().numpy()
    mean_mass = mass.mean(dim=0).cpu().numpy()
    mass_conc, spatial_disp = compute_slot_fragmentation(attn_masks)

    return {
        "attn_key": attn_key,
        "num_slots": int(attn_masks.shape[1]),
        "centroid_std": centroid_std,
        "mean_mass": mean_mass,
        "mass_concentration": mass_conc,
        "spatial_dispersion": spatial_disp,
        "mean_centroid_std": float(centroid_std.mean()),
        "median_centroid_std": float(np.median(centroid_std)),
        "max_centroid_std": float(centroid_std.max()),
        "min_centroid_std": float(centroid_std.min()),
    }


def print_slot_position_stats(attn_masks, name="attention"):
    stats = collect_slot_position_stats(attn_masks, attn_key=name)

    print(f"\n[{name}] slot position stats")
    for k in range(stats["num_slots"]):
        print(
            f"slot {k:02d} | centroid_std={stats['centroid_std'][k]:.4f} "
            f"| mean_mass={stats['mean_mass'][k]:.6f} "
            f"| conc={stats['mass_concentration'][k]:.3f} "
            f"| disp={stats['spatial_dispersion'][k]:.4f}"
        )


def _classify_centroid_std(value: float, positional_thr: float, healthy_thr: float) -> str:
    if value < positional_thr:
        return "positional"
    if value < healthy_thr:
        return "mixed"
    return "dynamic"


def _classify_fragmentation(
    conc: float, disp: float, conc_thr: float, disp_thr: float
) -> str:
    """fragmented if low concentration AND high spatial dispersion."""
    if conc < conc_thr and disp > disp_thr:
        return "fragmented"
    return "coherent"


def write_slot_stats_csv(records: list[dict], csv_path: Path):
    """One row per (video, attn_key, slot)."""
    fieldnames = [
        "video_id", "attn_key", "slot",
        "centroid_std", "mean_mass", "centroid_label",
        "mass_concentration", "spatial_dispersion", "frag_label",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            for k in range(rec["num_slots"]):
                writer.writerow({
                    "video_id": rec["video_id"],
                    "attn_key": rec["attn_key"],
                    "slot": k,
                    "centroid_std": f"{rec['centroid_std'][k]:.6f}",
                    "mean_mass": f"{rec['mean_mass'][k]:.6f}",
                    "centroid_label": rec["centroid_labels"][k],
                    "mass_concentration": f"{rec['mass_concentration'][k]:.4f}",
                    "spatial_dispersion": f"{rec['spatial_dispersion'][k]:.6f}",
                    "frag_label": rec["frag_labels"][k],
                })


def summarize_batch_records(
    records: list[dict],
    positional_thr: float,
    healthy_thr: float,
    dead_slot_mass_ratio: float,
    frag_conc_thr: float = 0.40,
    frag_disp_thr: float = 0.06,
):
    """Aggregate stats grouped by attn_key."""
    if not records:
        return {}

    summary = {}
    attn_keys = sorted({r["attn_key"] for r in records})
    for attn_key in attn_keys:
        key_records = [r for r in records if r["attn_key"] == attn_key]
        num_videos = len(key_records)
        num_slots = key_records[0]["num_slots"]

        all_std = np.array([r["centroid_std"] for r in key_records])  # [V, K]
        all_mass = np.array([r["mean_mass"] for r in key_records])      # [V, K]
        all_conc = np.array([r["mass_concentration"] for r in key_records])
        all_disp = np.array([r["spatial_dispersion"] for r in key_records])

        per_slot_std_mean = all_std.mean(axis=0)
        per_slot_std_median = np.median(all_std, axis=0)
        per_slot_conc_median = np.median(all_conc, axis=0)
        per_slot_disp_median = np.median(all_disp, axis=0)

        labels = np.array([
            [_classify_centroid_std(v, positional_thr, healthy_thr) for v in row]
            for row in all_std
        ])
        positional_ratio = float((labels == "positional").mean())
        dynamic_ratio = float((labels == "dynamic").mean())

        frag_flags = (all_conc < frag_conc_thr) & (all_disp > frag_disp_thr)
        fragmented_ratio = float(frag_flags.mean())

        dead_slot_flags = []
        if attn_key == "attention":
            for row in all_mass:
                med = float(np.median(row))
                dead_slot_flags.append(row < med * dead_slot_mass_ratio)
            dead_slot_ratio = float(np.mean(dead_slot_flags))
        else:
            dead_slot_ratio = None

        summary[attn_key] = {
            "num_videos": num_videos,
            "num_slots": num_slots,
            "mean_centroid_std_overall": float(all_std.mean()),
            "median_centroid_std_overall": float(np.median(all_std)),
            "p25_centroid_std_overall": float(np.percentile(all_std, 25)),
            "p75_centroid_std_overall": float(np.percentile(all_std, 75)),
            "positional_slot_ratio": positional_ratio,
            "dynamic_slot_ratio": dynamic_ratio,
            "dead_slot_ratio": dead_slot_ratio,
            "mean_mass_concentration_overall": float(all_conc.mean()),
            "median_mass_concentration_overall": float(np.median(all_conc)),
            "mean_spatial_dispersion_overall": float(all_disp.mean()),
            "median_spatial_dispersion_overall": float(np.median(all_disp)),
            "fragmented_slot_ratio": fragmented_ratio,
            "per_slot_centroid_std_mean": per_slot_std_mean.tolist(),
            "per_slot_centroid_std_median": per_slot_std_median.tolist(),
            "per_slot_mass_conc_median": per_slot_conc_median.tolist(),
            "per_slot_spatial_disp_median": per_slot_disp_median.tolist(),
        }

    return summary


def write_batch_summary(
    records: list[dict],
    out_dir: Path,
    positional_thr: float,
    healthy_thr: float,
    dead_slot_mass_ratio: float,
    frag_conc_thr: float = 0.40,
    frag_disp_thr: float = 0.06,
    summary_title: str = "Stage 1 Slot Position Batch Summary",
):
    csv_path = out_dir / "slot_position_stats.csv"
    txt_path = out_dir / "batch_summary.txt"
    json_path = out_dir / "batch_summary.json"

    write_slot_stats_csv(records, csv_path)

    summary = summarize_batch_records(
        records, positional_thr, healthy_thr, dead_slot_mass_ratio,
        frag_conc_thr=frag_conc_thr, frag_disp_thr=frag_disp_thr,
    )

    lines = [
        summary_title,
        "=" * 60,
        f"Videos analyzed: {len({r['video_id'] for r in records})}",
        f"Thresholds: positional centroid_std < {positional_thr:.3f}, "
        f"dynamic >= {healthy_thr:.3f}",
        f"Fragmented: mass_concentration < {frag_conc_thr:.2f} AND "
        f"spatial_dispersion > {frag_disp_thr:.3f}",
    ]
    if any(r["attn_key"] == "attention" for r in records):
        lines.append(
            f"Dead slot (attention only): mean_mass < "
            f"{dead_slot_mass_ratio:.2f} * per-video median mass"
        )
    lines.append("")

    verdicts = []
    for attn_key, stats in summary.items():
        lines.extend([
            f"[{attn_key}]",
            f"  mean centroid_std    : {stats['mean_centroid_std_overall']:.4f}",
            f"  median centroid_std  : {stats['median_centroid_std_overall']:.4f}",
            f"  p25 / p75            : {stats['p25_centroid_std_overall']:.4f} / "
            f"{stats['p75_centroid_std_overall']:.4f}",
            f"  positional slot ratio: {100 * stats['positional_slot_ratio']:.1f}% "
            f"(centroid_std < {positional_thr:.3f})",
            f"  dynamic slot ratio   : {100 * stats['dynamic_slot_ratio']:.1f}% "
            f"(centroid_std >= {healthy_thr:.3f})",
            f"  median mass_conc     : {stats['median_mass_concentration_overall']:.3f}",
            f"  median spatial_disp  : {stats['median_spatial_dispersion_overall']:.4f}",
            f"  fragmented slot ratio: {100 * stats['fragmented_slot_ratio']:.1f}% "
            f"(low conc AND high disp)",
        ])
        if stats["dead_slot_ratio"] is not None:
            lines.append(
                f"  dead slot ratio      : {100 * stats['dead_slot_ratio']:.1f}%"
            )

        lines.append("  per-slot median centroid_std / conc / disp:")
        for k in range(len(stats["per_slot_centroid_std_median"])):
            v_std = stats["per_slot_centroid_std_median"][k]
            v_conc = stats["per_slot_mass_conc_median"][k]
            v_disp = stats["per_slot_spatial_disp_median"][k]
            pos_label = _classify_centroid_std(v_std, positional_thr, healthy_thr)
            frag_label = _classify_fragmentation(
                v_conc, v_disp, frag_conc_thr, frag_disp_thr
            )
            lines.append(
                f"    slot {k:02d}: std={v_std:.4f} "
                f"conc={v_conc:.3f} disp={v_disp:.4f}  "
                f"({pos_label}, {frag_label})"
            )
        lines.append("")

        if stats["positional_slot_ratio"] >= 0.6:
            verdict = "severe_positional_collapse"
        elif stats["fragmented_slot_ratio"] >= 0.4:
            verdict = "severe_fragmentation"
        elif stats["positional_slot_ratio"] >= 0.35:
            verdict = "moderate_positional_bias"
        elif stats["fragmented_slot_ratio"] >= 0.2:
            verdict = "moderate_fragmentation"
        elif stats["dynamic_slot_ratio"] >= 0.25:
            verdict = "partially_object_centric"
        else:
            verdict = "unclear_mixed"
        verdicts.append((attn_key, verdict))
        lines.append(f"  verdict: {verdict}")
        lines.append("")

    txt_path.write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "thresholds": {
            "positional_centroid_std": positional_thr,
            "healthy_centroid_std": healthy_thr,
            "dead_slot_mass_ratio": dead_slot_mass_ratio,
            "fragmentation_concentration": frag_conc_thr,
            "fragmentation_dispersion": frag_disp_thr,
        },
        "summary": summary,
        "verdicts": {k: v for k, v in verdicts},
        "num_videos": len({r["video_id"] for r in records}),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logging.info(f"Wrote batch CSV  -> {csv_path}")
    logging.info(f"Wrote batch summary -> {txt_path}")
    logging.info(f"Wrote batch JSON  -> {json_path}")
    for attn_key, verdict in verdicts:
        logging.info(f"  [{attn_key}] verdict: {verdict}")


def _subsample_frame_indices(num_frames: int, max_frames: int) -> list[int]:
    if num_frames <= max_frames:
        return list(range(num_frames))
    return np.linspace(0, num_frames - 1, max_frames, dtype=int).tolist()


def scene_cut_settings_from_config(config_path: str) -> dict:
    """Read ``data.scene_cut`` (or top-level ``scene_cut``) from a YAML config."""
    from utils.config import load_config

    cfg = load_config(config_path)
    data = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    scene = data.get("data", {}).get("scene_cut") or data.get("scene_cut", {})
    return {
        "enabled": bool(scene.get("enable", True)),
        "method": scene.get("method", "hsv_bhattacharyya"),
        "threshold": float(scene.get("threshold", 0.35)),
        "h_bins": int(scene.get("h_bins", 50)),
        "s_bins": int(scene.get("s_bins", 60)),
    }


def list_video_candidates(
    video_dir: Path,
    scan_pool: int | None,
    video_ids: list[str] | None = None,
) -> list[tuple[str, Path]]:
    """Enumerate videos to score; optionally cap pool size (sorted by path)."""
    if video_ids:
        return find_videos(video_dir, len(video_ids), video_ids)

    candidates: list[Path] = []
    for ext in (".mp4", ".avi", ".mkv", ".webm"):
        candidates.extend(sorted(video_dir.glob(f"*{ext}")))
    if len(candidates) == 0:
        raise FileNotFoundError(f"No videos found in {video_dir}")
    if scan_pool is not None and scan_pool > 0:
        candidates = candidates[:scan_pool]
    return [(p.stem, p) for p in candidates]


def score_video_scene_cuts(
    vid_path: Path,
    num_frames: int,
    image_size: int,
    scene_cut_kwargs: dict,
) -> dict:
    """Count scene cuts on uniformly sampled frames (same logic as training dataloader)."""
    from data.video_chatgpt_dataset import compute_scene_cut_mask, load_video as load_video_vcg

    frames = load_video_vcg(str(vid_path), num_frames=num_frames, image_size=image_size)
    mask, scores = compute_scene_cut_mask(frames, **scene_cut_kwargs)
    return {
        "num_cuts": int(mask.sum()),
        "cut_rate": float(mask.mean()) if len(mask) else 0.0,
        "max_score": float(scores.max()) if len(scores) else 0.0,
        "mean_score": float(scores.mean()) if len(scores) else 0.0,
    }


def rank_videos_by_scene_cuts(
    candidates: list[tuple[str, Path]],
    num_frames: int,
    image_size: int,
    scene_cut_kwargs: dict,
) -> list[tuple[str, Path, dict]]:
    """Score and sort all candidates by scene-cut count (descending)."""
    scored: list[tuple[str, Path, dict]] = []
    for i, (vid_id, vid_path) in enumerate(candidates, 1):
        try:
            stats = score_video_scene_cuts(
                vid_path, num_frames, image_size, scene_cut_kwargs,
            )
            scored.append((vid_id, vid_path, stats))
            if i % 50 == 0 or i == len(candidates):
                logging.info(f"  scene-cut scan {i}/{len(candidates)}")
        except Exception as exc:
            logging.warning(f"  skip {vid_id}: {exc}")

    scored.sort(
        key=lambda x: (
            -x[2]["num_cuts"],
            -x[2]["cut_rate"],
            -x[2]["max_score"],
        ),
    )
    return scored


def write_scene_cut_selection_manifest(
    out_dir: Path,
    selected: list[tuple[str, Path, dict]],
    all_scored: list[tuple[str, Path, dict]] | None = None,
    scene_cut_kwargs: dict | None = None,
):
    """Write JSON/txt manifest of videos chosen for high scene-cut rate."""
    payload = {
        "scene_cut_detector": scene_cut_kwargs or {},
        "selected": [
            {"video_id": vid, "path": str(path), **stats}
            for vid, path, stats in selected
        ],
    }
    if all_scored is not None:
        payload["top_scored"] = [
            {"video_id": vid, "path": str(path), **stats}
            for vid, path, stats in all_scored[: max(len(selected) * 3, 20)]
        ]

    json_path = out_dir / "scene_cut_selection.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = ["Videos selected by scene-cut count (descending)", "=" * 50]
    if scene_cut_kwargs:
        lines.append(
            f"detector: enabled={scene_cut_kwargs.get('enabled')} "
            f"method={scene_cut_kwargs.get('method')} "
            f"threshold={scene_cut_kwargs.get('threshold')}"
        )
    lines.append("")
    for rank, (vid, path, stats) in enumerate(selected, 1):
        lines.append(
            f"{rank:2d}. {vid} | cuts={stats['num_cuts']} "
            f"rate={stats['cut_rate']:.3f} max_score={stats['max_score']:.3f} | {path}"
        )
    txt_path = out_dir / "scene_cut_selection.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logging.info(f"Wrote scene-cut manifest -> {json_path}")


def add_scene_cut_selection_args(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--select_high_scene_cuts", action="store_true",
        help="Scan videos and pick those with the most scene cuts in sampled frames",
    )
    parser.add_argument(
        "--scene_cut_scan_pool", type=int, default=300,
        help="Max videos to scan when --select_high_scene_cuts (ignored if --video_ids set)",
    )
    parser.add_argument(
        "--scene_cut_min_cuts", type=int, default=2,
        help="Prefer videos with at least this many detected cuts",
    )
    parser.add_argument(
        "--scene_cut_threshold", type=float, default=None,
        help="Override config scene_cut.threshold (default: read from --config)",
    )


def resolve_visualization_videos(
    args,
    video_dir: Path,
    out_dir: Path,
) -> list[tuple[str, Path, dict | None]]:
    """
    Returns list of (video_id, path, scene_cut_stats_or_None).
    When --select_high_scene_cuts, stats dict is populated and manifest is written.
    """
    if not getattr(args, "select_high_scene_cuts", False):
        paths = find_videos(video_dir, args.num_videos, args.video_ids)
        return [(vid, path, None) for vid, path in paths]

    scene_kw = scene_cut_settings_from_config(args.config)
    if args.scene_cut_threshold is not None:
        scene_kw["threshold"] = float(args.scene_cut_threshold)

    scan_pool = None if args.video_ids else args.scene_cut_scan_pool
    candidates = list_video_candidates(video_dir, scan_pool, args.video_ids)
    logging.info(
        f"Scanning {len(candidates)} videos for scene cuts "
        f"(num_frames={args.num_frames}, threshold={scene_kw['threshold']})",
    )

    scored = rank_videos_by_scene_cuts(
        candidates, args.num_frames, args.image_size, scene_kw,
    )
    strong = [x for x in scored if x[2]["num_cuts"] >= args.scene_cut_min_cuts]
    if len(strong) < args.num_videos:
        logging.warning(
            f"Only {len(strong)} videos have >= {args.scene_cut_min_cuts} cuts; "
            f"filling from next-best",
        )
    selected = (strong or scored)[: args.num_videos]

    write_scene_cut_selection_manifest(
        out_dir, selected, all_scored=scored, scene_cut_kwargs=scene_kw,
    )
    for vid, _path, stats in selected:
        logging.info(
            f"  selected {vid}: cuts={stats['num_cuts']} "
            f"rate={stats['cut_rate']:.3f}",
        )
    return selected


DEFAULT_VIS_VARIANTS = (
    {
        "name": "A_attn_norm_frame_slot",
        "attn_key": "attention_normalized",
        "mask_norm_mode": "frame_slot",
        "description": "attention_normalized + per-slot normalize (relative peak only)",
    },
    {
        "name": "B_attn_norm_global_percentile",
        "attn_key": "attention_normalized",
        "mask_norm_mode": "global_percentile",
        "description": "attention_normalized + global percentile (true activation strength)",
    },
    {
        "name": "C_attn_competitive_global_percentile",
        "attn_key": "attention",
        "mask_norm_mode": "global_percentile",
        "description": "slot-competitive attention + global percentile",
    },
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Stage 1 slot attention grid visualization",
    )
    parser.add_argument("--checkpoint", required=True, help="Stage-1 best.ckpt path")
    parser.add_argument(
        "--config", required=True,
        help="Stage-1 config, e.g. configs/slotnarrative_stage1.yaml",
    )
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_videos", type=int, default=5)
    parser.add_argument(
        "--num_frames", type=int, default=24,
        help="Frames sampled per video (uniform)",
    )
    parser.add_argument(
        "--grid_num_frames", type=int, default=100,
        help="Max rows in the output grid (even subsample if num_frames is larger)",
    )
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--video_ids", nargs="+", default=None,
        help="Specific video ids (with or without v_ prefix)",
    )
    parser.add_argument(
        "--num_slots_to_show", type=int, default=8,
        help="Number of slot columns to render",
    )
    parser.add_argument(
        "--output_name", default="slot_attention_grid.png",
        help="Output filename when --all_variants is not set",
    )
    parser.add_argument(
        "--attn_key",
        default="attention_normalized",
        choices=["attention_normalized", "attention"],
        help="Which attention tensor to visualize.",
    )
    parser.add_argument(
        "--mask_norm_mode",
        default="global_percentile",
        choices=["none", "frame_slot", "slot_video", "global", "global_percentile"],
        help="Mask normalization mode for visualization.",
    )
    parser.add_argument(
        "--all_variants", action="store_true",
        help="Save A/B/C recommended variants (overrides --attn_key / --mask_norm_mode)",
    )
    parser.add_argument(
        "--stats_only", action="store_true",
        help="Only collect slot position stats and batch summary (skip image rendering)",
    )
    parser.add_argument(
        "--centroid_std_positional_threshold", type=float, default=0.03,
        help="centroid_std below this => positional slot",
    )
    parser.add_argument(
        "--centroid_std_healthy_threshold", type=float, default=0.07,
        help="centroid_std above this => dynamic / object-like slot",
    )
    parser.add_argument(
        "--dead_slot_mass_ratio", type=float, default=0.05,
        help="For attention: mean_mass below this fraction of per-video median => dead slot",
    )
    parser.add_argument(
        "--fragmentation_concentration_threshold", type=float, default=0.40,
        help="mass_concentration below this AND high dispersion => fragmented slot",
    )
    parser.add_argument(
        "--fragmentation_dispersion_threshold", type=float, default=0.06,
        help="spatial_dispersion above this AND low concentration => fragmented slot",
    )
    add_scene_cut_selection_args(parser)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    video_entries = resolve_visualization_videos(
        args, Path(args.video_dir), out_dir,
    )
    logging.info(f"Will visualize {len(video_entries)} videos -> {out_dir}")

    model, _cfg = _load_stage1_encoder(args.config, args.checkpoint, device)

    batch_records: list[dict] = []
    positional_thr = args.centroid_std_positional_threshold
    healthy_thr = args.centroid_std_healthy_threshold
    frag_conc_thr = args.fragmentation_concentration_threshold
    frag_disp_thr = args.fragmentation_dispersion_threshold

    for vid_id, vid_path, scene_stats in video_entries:
        logging.info(f"=== {vid_id} ({vid_path}) ===")
        if scene_stats is not None:
            logging.info(
                f"  scene cuts: {scene_stats['num_cuts']} "
                f"(rate={scene_stats['cut_rate']:.3f})",
            )
        vid_out = out_dir / vid_id
        vid_out.mkdir(parents=True, exist_ok=True)

        try:
            frames_raw = load_video_vcg(
                str(vid_path),
                num_frames=args.num_frames,
                image_size=args.image_size,
            )
        except Exception as exc:
            logging.warning(f"  failed to load video: {exc}")
            continue

        frames_norm = _normalize_video(frames_raw).to(device)
        outputs = model(
            frames_norm,
            return_features=True,
            return_reconstruction=False,
        )

        if args.all_variants:
            variants = DEFAULT_VIS_VARIANTS
        else:
            variants = [{
                "name": Path(args.output_name).stem,
                "attn_key": args.attn_key,
                "mask_norm_mode": args.mask_norm_mode,
                "description": f"{args.attn_key} | {args.mask_norm_mode}",
            }]

        stats_attn_keys = ["attention_normalized", "attention"]
        for attn_key in stats_attn_keys:
            if attn_key not in outputs:
                logging.warning(f"  skip stats for {attn_key!r}: missing output key")
                continue
            attn_cpu = outputs[attn_key][0].detach().cpu()
            print_slot_position_stats(attn_cpu, name=attn_key)

            stats = collect_slot_position_stats(attn_cpu, attn_key=attn_key)
            stats["video_id"] = vid_id
            stats["centroid_labels"] = [
                _classify_centroid_std(v, positional_thr, healthy_thr)
                for v in stats["centroid_std"]
            ]
            stats["frag_labels"] = [
                _classify_fragmentation(c, d, frag_conc_thr, frag_disp_thr)
                for c, d in zip(stats["mass_concentration"], stats["spatial_dispersion"])
            ]
            batch_records.append(stats)

        if args.stats_only:
            continue

        for variant in variants:
            attn_key = variant["attn_key"]
            if attn_key not in outputs:
                logging.warning(f"  skip {variant['name']}: missing output key {attn_key!r}")
                continue

            attention = outputs[attn_key][0].detach().cpu()
            frame_idxs = _subsample_frame_indices(
                attention.shape[0], args.grid_num_frames,
            )

            if args.all_variants:
                save_path = vid_out / f"slot_attention_grid_{variant['name']}.png"
            else:
                save_path = vid_out / args.output_name

            title = f"{vid_id} | {variant['description']}"
            if scene_stats is not None:
                title += (
                    f" | cuts={scene_stats['num_cuts']} "
                    f"({scene_stats['cut_rate']:.2f})"
                )
            visualize_slot_attention_grid(
                frames_norm[0],
                attention,
                save_path,
                num_slots_to_show=args.num_slots_to_show,
                frame_indices=frame_idxs,
                title=title,
                mask_norm_mode=variant["mask_norm_mode"],
            )
            logging.info(f"  saved {save_path}")

    if batch_records:
        write_batch_summary(
            batch_records,
            out_dir,
            positional_thr=positional_thr,
            healthy_thr=healthy_thr,
            dead_slot_mass_ratio=args.dead_slot_mass_ratio,
            frag_conc_thr=frag_conc_thr,
            frag_disp_thr=frag_disp_thr,
        )
    else:
        logging.warning("No slot position stats collected.")


if __name__ == "__main__":
    main()
