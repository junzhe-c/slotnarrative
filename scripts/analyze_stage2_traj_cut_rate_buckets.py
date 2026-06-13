"""
Bucket Stage-2 trajectory metrics by scene-cut rate (low / mid / high).

Phase 1 — fast scan: only ``compute_scene_cut_mask`` on uniformly sampled frames.
Phase 2 — full forward: Stage-2 traj + cos(cut) vs cos(continuous) on sampled videos
          per bucket (default 4 videos each).

Outputs under ``--output_dir``:
  - scan_all.json / scan_all.csv        — cut_rate for every scanned video
  - bucket_summary.json / .txt / .csv   — per-bucket aggregates
  - bucket_comparison.png               — bar chart: cut vs cont cos by bucket
  - per_video_metrics.csv               — one row per analyzed video

Usage:
    python scripts/analyze_stage2_traj_cut_rate_buckets.py \\
        --checkpoint /root/autodl-tmp/outputs/stage2_real/checkpoints/best.ckpt \\
        --config configs/stage2_real_video.yaml \\
        --video_dir /root/autodl-tmp/ActivityNet_Train_Videos_Video-ChatGPT/activitynet_videos \\
        --output_dir outputs/stage2_traj_bucket_scan \\
        --scan_pool 400 \\
        --per_bucket 4 \\
        --num_frames 100
"""

from __future__ import annotations

import argparse
import csv
import json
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
from visualize_stage1 import _load_stage2_module, _normalize_video, _np_batch0, measure_slot_identity_collapse
from visualize_stage1_slot_grid import list_video_candidates, scene_cut_settings_from_config
from visualize_stage2_trajectory_scene_cut import (
    consecutive_cos,
    run_stage2_with_scene_cut,
    shot_segments,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

# Fixed buckets (cut_rate = fraction of T-1 transitions flagged as cuts)
BUCKET_BOUNDS = {
    "low": (0.0, 0.10),
    "mid": (0.10, 0.35),
    "high": (0.35, 1.01),
}


def assign_bucket(cut_rate: float) -> str | None:
    for name, (lo, hi) in BUCKET_BOUNDS.items():
        if lo <= cut_rate < hi:
            return name
    return None


def scan_video_cut_rate(
    vid_id: str,
    vid_path: Path,
    num_frames: int,
    image_size: int,
    scene_kw: dict,
) -> dict | None:
    try:
        frames = load_video_vcg(str(vid_path), num_frames=num_frames, image_size=image_size)
        mask, scores = compute_scene_cut_mask(frames, **scene_kw)
        n_trans = max(len(mask), 1)
        cut_rate = float(mask.mean())
        segments = shot_segments(mask, frames.shape[0])
        shot_lengths = [e - s + 1 for s, e in segments]
        return {
            "video_id": vid_id,
            "path": str(vid_path),
            "num_cuts": int(mask.sum()),
            "cut_rate": cut_rate,
            "n_transitions": int(n_trans),
            "n_continuous_pairs": int((~mask).sum()),
            "mean_shot_len": float(np.mean(shot_lengths)) if shot_lengths else 0.0,
            "median_shot_len": float(np.median(shot_lengths)) if shot_lengths else 0.0,
            "max_cut_score": float(scores.max()) if len(scores) else 0.0,
            "bucket": assign_bucket(cut_rate),
        }
    except Exception as exc:
        logging.warning(f"  scan failed {vid_id}: {exc}")
        return None


def select_videos_per_bucket(
    scanned: list[dict],
    per_bucket: int,
) -> list[dict]:
    """Pick ``per_bucket`` videos per bucket, spread across cut_rate inside bucket."""
    selected: list[dict] = []
    for bucket in ("low", "mid", "high"):
        pool = [r for r in scanned if r.get("bucket") == bucket]
        if not pool:
            logging.warning(f"  bucket '{bucket}': no videos in scan pool")
            continue
        pool.sort(key=lambda r: r["cut_rate"])
        n = len(pool)
        if n <= per_bucket:
            chosen = pool
        else:
            idxs = np.linspace(0, n - 1, per_bucket, dtype=int)
            chosen = [pool[i] for i in idxs]
        selected.extend(chosen)
        logging.info(
            f"  bucket '{bucket}': selected {len(chosen)} / {n} "
            f"(cut_rate {chosen[0]['cut_rate']:.3f} … {chosen[-1]['cut_rate']:.3f})",
        )
    return selected


@torch.inference_mode()
def analyze_video_traj(
    module,
    device: torch.device,
    record: dict,
    num_frames: int,
    image_size: int,
    scene_kw: dict,
) -> dict | None:
    vid_id = record["video_id"]
    try:
        frames_raw = load_video_vcg(
            record["path"], num_frames=num_frames, image_size=image_size,
        )
        cut_mask, _ = compute_scene_cut_mask(frames_raw, **scene_kw)
        scene_cut_b = torch.from_numpy(cut_mask).bool().unsqueeze(0).to(device)
        frames_norm = _normalize_video(frames_raw).to(device)
        s2 = run_stage2_with_scene_cut(module, frames_norm, scene_cut_b)

        traj = _np_batch0(s2["traj"])
        cos_seq = consecutive_cos(traj)
        traj_stats = measure_slot_identity_collapse(traj)

        is_cut = cut_mask.astype(bool)
        cont = ~is_cut
        cut_vals = cos_seq[is_cut].ravel() if is_cut.any() else np.array([])
        cont_vals = cos_seq[cont].ravel() if cont.any() else np.array([])

        persistent = _np_batch0(s2.get("persistent"))
        pers_cut_mean = pers_cont_mean = pers_delta = None
        if persistent is not None:
            pcos = consecutive_cos(persistent)
            p_cut = pcos[is_cut].ravel() if is_cut.any() else np.array([])
            p_cont = pcos[cont].ravel() if cont.any() else np.array([])
            if len(p_cut):
                pers_cut_mean = float(p_cut.mean())
            if len(p_cont):
                pers_cont_mean = float(p_cont.mean())
            if len(p_cut) and len(p_cont):
                pers_delta = pers_cont_mean - pers_cut_mean

        out = {
            **record,
            "traj_overall_cos": float(traj_stats["mean_consecutive_cos"]),
            "cut_cos_mean": float(cut_vals.mean()) if len(cut_vals) else None,
            "cut_cos_std": float(cut_vals.std()) if len(cut_vals) else None,
            "cut_cos_min": float(cut_vals.min()) if len(cut_vals) else None,
            "cont_cos_mean": float(cont_vals.mean()) if len(cont_vals) else None,
            "cont_cos_std": float(cont_vals.std()) if len(cont_vals) else None,
            "delta_cont_minus_cut": (
                float(cont_vals.mean() - cut_vals.mean())
                if len(cut_vals) and len(cont_vals) else None
            ),
            "n_cut_pairs": int(is_cut.sum()),
            "n_cont_pairs": int(cont.sum()),
            "pers_cut_cos_mean": pers_cut_mean,
            "pers_cont_cos_mean": pers_cont_mean,
            "pers_delta_cont_minus_cut": pers_delta,
        }
        return out
    except Exception as exc:
        logging.warning(f"  traj analyze failed {vid_id}: {exc}")
        return None


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def aggregate_bucket(rows: list[dict]) -> dict:
    def _agg(key: str):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return None
        a = np.array(vals, dtype=np.float64)
        return {
            "mean": float(a.mean()),
            "std": float(a.std()),
            "min": float(a.min()),
            "max": float(a.max()),
            "n": len(vals),
        }

    return {
        "n_videos": len(rows),
        "cut_rate": _agg("cut_rate"),
        "mean_shot_len": _agg("mean_shot_len"),
        "cut_cos_mean": _agg("cut_cos_mean"),
        "cont_cos_mean": _agg("cont_cos_mean"),
        "delta_cont_minus_cut": _agg("delta_cont_minus_cut"),
        "traj_overall_cos": _agg("traj_overall_cos"),
        "pers_delta_cont_minus_cut": _agg("pers_delta_cont_minus_cut"),
    }


def plot_bucket_comparison(
    per_video: list[dict],
    bucket_agg: dict,
    save_path: Path,
):
    buckets = ["low", "mid", "high"]
    labels = ["low\n(<10%)", "mid\n(10–35%)", "high\n(≥35%)"]
    x = np.arange(len(buckets))
    w = 0.35

    cut_means, cont_means, deltas = [], [], []
    for b in buckets:
        agg = bucket_agg.get(b, {})
        cut_means.append(agg.get("cut_cos_mean", {}).get("mean") or 0)
        cont_means.append(agg.get("cont_cos_mean", {}).get("mean") or 0)
        deltas.append(agg.get("delta_cont_minus_cut", {}).get("mean") or 0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    ax.bar(x - w / 2, cut_means, width=w, color="#e74c3c", label="cut transitions")
    ax.bar(x + w / 2, cont_means, width=w, color="#2ecc71", label="continuous")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean cos(traj_t, traj_{t+1})")
    ax.set_ylim(0.85, 1.02)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Trajectory stability by cut-rate bucket")

    ax = axes[1]
    colors = ["#3498db", "#9b59b6", "#e67e22"]
    bars = ax.bar(x, deltas, width=0.5, color=colors)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Δ mean cos (continuous − cut)")
    ax.set_title("Separation: higher = continuous more stable than cut")
    ax.grid(axis="y", alpha=0.3)
    for bar, d in zip(bars, deltas):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
            f"{d:.4f}", ha="center", va="bottom", fontsize=9,
        )

    n_per = {b: bucket_agg.get(b, {}).get("n_videos", 0) for b in buckets}
    fig.suptitle(
        f"Stage 2 traj vs scene-cut rate | analyzed per bucket: "
        f"low={n_per['low']} mid={n_per['mid']} high={n_per['high']}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def write_bucket_summary_txt(path: Path, bucket_agg: dict, bounds: dict):
    lines = [
        "Stage 2 trajectory — cut-rate bucket summary",
        "=" * 55,
        f"Buckets: low {bounds['low']}, mid {bounds['mid']}, high {bounds['high']}",
        "",
    ]
    for b in ("low", "mid", "high"):
        agg = bucket_agg.get(b)
        if not agg or agg["n_videos"] == 0:
            lines.append(f"[{b}] — no videos")
            lines.append("")
            continue
        lines.append(f"[{b}] n_videos={agg['n_videos']}")
        cr = agg.get("cut_rate", {})
        if cr:
            lines.append(f"  cut_rate: {cr['mean']:.3f} ± {cr['std']:.3f} "
                         f"(range {cr['min']:.3f}-{cr['max']:.3f})")
        msl = agg.get("mean_shot_len", {})
        if msl:
            lines.append(f"  mean_shot_len: {msl['mean']:.1f} frames")
        cc = agg.get("cut_cos_mean", {})
        ct = agg.get("cont_cos_mean", {})
        d = agg.get("delta_cont_minus_cut", {})
        if cc and ct and d:
            lines.append(f"  cut_cos_mean:  {cc['mean']:.4f} ± {cc['std']:.4f}")
            lines.append(f"  cont_cos_mean: {ct['mean']:.4f} ± {ct['std']:.4f}")
            lines.append(f"  Δ(cont-cut):   {d['mean']:.4f} ± {d['std']:.4f}")
        ov = agg.get("traj_overall_cos", {})
        if ov:
            lines.append(f"  overall traj cos: {ov['mean']:.4f}")
        lines.append("")
    lines.append("Interpretation:")
    lines.append("  Δ > 0 across buckets => cut transitions less stable (expected).")
    lines.append("  |Δ| should grow from low → high cut_rate if cut handling works.")
    path.write_text("\n".join(lines))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Analyze Stage-2 traj metrics bucketed by scene-cut rate",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--scan_pool", type=int, default=400,
                        help="Videos to fast-scan for cut_rate")
    parser.add_argument("--per_bucket", type=int, default=4,
                        help="Videos per bucket for full traj forward")
    parser.add_argument("--num_frames", type=int, default=100)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scene_cut_threshold", type=float, default=None)
    parser.add_argument(
        "--skip_scan_if_exists", action="store_true",
        help="Reuse output_dir/scan_all.json if present",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_kw = scene_cut_settings_from_config(args.config)
    if args.scene_cut_threshold is not None:
        scene_kw["threshold"] = float(args.scene_cut_threshold)

    scan_path = out_dir / "scan_all.json"
    if args.skip_scan_if_exists and scan_path.exists():
        scanned = json.loads(scan_path.read_text())
        logging.info(f"Loaded {len(scanned)} scan records from {scan_path}")
    else:
        candidates = list_video_candidates(Path(args.video_dir), args.scan_pool, None)
        logging.info(f"Fast-scanning {len(candidates)} videos for cut_rate...")
        scanned = []
        for i, (vid_id, vid_path) in enumerate(candidates):
            if (i + 1) % 50 == 0:
                logging.info(f"  scan {i + 1}/{len(candidates)}")
            row = scan_video_cut_rate(
                vid_id, vid_path, args.num_frames, args.image_size, scene_kw,
            )
            if row:
                scanned.append(row)
        scan_path.write_text(json.dumps(scanned, indent=2))
        write_csv(
            out_dir / "scan_all.csv", scanned,
            ["video_id", "cut_rate", "num_cuts", "n_continuous_pairs",
             "mean_shot_len", "median_shot_len", "bucket"],
        )
        logging.info(f"Wrote scan -> {scan_path}")

    # Scan distribution
    for b in ("low", "mid", "high"):
        n = sum(1 for r in scanned if r.get("bucket") == b)
        logging.info(f"  scan bucket '{b}': {n} videos")

    selected = select_videos_per_bucket(scanned, args.per_bucket)
    if not selected:
        logging.error("No videos selected for traj analysis; widen --scan_pool")
        return

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    module, _ = _load_stage2_module(args.config, args.checkpoint, device)

    per_video: list[dict] = []
    for rec in selected:
        logging.info(f"=== analyze {rec['video_id']} (bucket={rec['bucket']}, "
                     f"cut_rate={rec['cut_rate']:.3f}) ===")
        row = analyze_video_traj(
            module, device, rec, args.num_frames, args.image_size, scene_kw,
        )
        if row:
            per_video.append(row)

    write_csv(
        out_dir / "per_video_metrics.csv", per_video,
        ["video_id", "bucket", "cut_rate", "num_cuts", "n_cont_pairs", "n_cut_pairs",
         "mean_shot_len", "cut_cos_mean", "cont_cos_mean", "delta_cont_minus_cut",
         "traj_overall_cos", "pers_delta_cont_minus_cut"],
    )

    bucket_agg = {}
    for b in ("low", "mid", "high"):
        rows = [r for r in per_video if r.get("bucket") == b]
        bucket_agg[b] = aggregate_bucket(rows)

    summary = {
        "bucket_bounds": BUCKET_BOUNDS,
        "scene_cut_detector": scene_kw,
        "scan_pool": args.scan_pool,
        "per_bucket": args.per_bucket,
        "num_frames": args.num_frames,
        "buckets": bucket_agg,
        "per_video": per_video,
    }
    (out_dir / "bucket_summary.json").write_text(json.dumps(summary, indent=2))
    write_bucket_summary_txt(out_dir / "bucket_summary.txt", bucket_agg, BUCKET_BOUNDS)
    plot_bucket_comparison(per_video, bucket_agg, out_dir / "bucket_comparison.png")

    logging.info(f"Done -> {out_dir}")
    for b in ("low", "mid", "high"):
        d = bucket_agg[b].get("delta_cont_minus_cut")
        if d:
            logging.info(
                f"  [{b}] Δ(cont-cut)={d['mean']:.4f} "
                f"(cut_cos={bucket_agg[b]['cut_cos_mean']['mean']:.4f}, "
                f"cont_cos={bucket_agg[b]['cont_cos_mean']['mean']:.4f})",
            )


if __name__ == "__main__":
    main()
