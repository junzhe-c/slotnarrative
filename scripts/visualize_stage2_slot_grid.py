"""
Stage 2 slot attention grid visualization.

Same paper-style grid as ``visualize_stage1_slot_grid.py``, but loads a
Stage-2 Lightning checkpoint (frozen SA backbone inside Stage2UnifiedModule).

Usage:
    python scripts/visualize_stage2_slot_grid.py \\
        --checkpoint outputs/stage2_real/checkpoints/best.ckpt \\
        --config configs/stage2_real_video.yaml \\
        --video_dir /path/to/videos \\
        --output_dir outputs/stage2_slot_grid

    # Pick videos with the most scene cuts (same detector as training)
    python scripts/visualize_stage2_slot_grid.py \\
        --checkpoint outputs/stage2_real/checkpoints/best.ckpt \\
        --config configs/stage2_real_video.yaml \\
        --video_dir /path/to/videos \\
        --output_dir outputs/stage2_slot_grid \\
        --select_high_scene_cuts \\
        --num_videos 5 \\
        --scene_cut_scan_pool 500 \\
        --num_frames 100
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

import torch

from data.video_chatgpt_dataset import load_video as load_video_vcg
from visualize_stage1 import _load_stage2_module, _normalize_video
from visualize_stage1_slot_grid import (
    DEFAULT_VIS_VARIANTS,
    _classify_centroid_std,
    _classify_fragmentation,
    _subsample_frame_indices,
    add_scene_cut_selection_args,
    collect_slot_position_stats,
    print_slot_position_stats,
    resolve_visualization_videos,
    visualize_slot_attention_grid,
    write_batch_summary,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


@torch.inference_mode()
def _run_stage2_encoder_forward(module, frames_norm: torch.Tensor) -> dict:
    """Forward through frozen SA backbone; returns encoder dict like Stage 1."""
    return module.model(
        frames_norm,
        return_features=True,
        return_reconstruction=False,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Stage 2 slot attention grid visualization (frozen SA backbone)",
    )
    parser.add_argument(
        "--checkpoint", required=True,
        help="Stage-2 Lightning ckpt, e.g. outputs/stage2_real/checkpoints/best.ckpt",
    )
    parser.add_argument(
        "--config", required=True,
        help="Stage-2 config, e.g. configs/stage2_real_video.yaml",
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
        "--num_slots_to_show", type=int, default=11,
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

    module, _cfg = _load_stage2_module(args.config, args.checkpoint, device)
    if getattr(module, "_sa_frozen", False):
        logging.info("SA backbone is frozen (expected for Stage 2)")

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
        outputs = _run_stage2_encoder_forward(module, frames_norm)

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
                logging.warning(
                    f"  skip {variant['name']}: missing output key {attn_key!r}",
                )
                continue

            attention = outputs[attn_key][0].detach().cpu()
            frame_idxs = _subsample_frame_indices(
                attention.shape[0], args.grid_num_frames,
            )

            if args.all_variants:
                save_path = vid_out / f"slot_attention_grid_{variant['name']}.png"
            else:
                save_path = vid_out / args.output_name

            title = f"{vid_id} | Stage2 SA | {variant['description']}"
            if scene_stats is not None:
                title += (
                    f" | cuts={scene_stats['num_cuts']} "
                    f"({scene_stats['cut_rate']:.2f})"
                )
            visualize_slot_attention_grid(
                frames_norm[0].cpu(),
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
            summary_title="Stage 2 Slot Position Batch Summary (frozen SA backbone)",
        )
    else:
        logging.warning("No slot position stats collected.")


if __name__ == "__main__":
    main()
