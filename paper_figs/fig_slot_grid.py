#!/usr/bin/env python3
"""Paper Fig: SlotVLM-style slot-attention matrix for Stage 1.

Rows are sampled video frames. Columns are the original frame followed by
individual slot-attention maps. This directly visualizes the Stage-1 object
bottleneck: patch tokens compete for K slots, and each slot becomes a soft
object/background mask.

Usage:
    python paper_figs/fig_slot_grid.py \
        --config configs/stage3_vqa.yaml \
        --checkpoint outputs/stage3_.../checkpoints/best.ckpt \
        --videos v1.mp4 \
        --n_show 4 --n_slots 11 \
        --out paper_figs/out/fig_slot_attention
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (PALETTE, attention_overlay, clean_attention_overlay, encode,
                    hex2rgb, load_frames, load_model, panel_label,
                    pick_interior, savefig, set_paper_style, style_axes_off,
                    time_label)


def pick_longest_scene(T: int, n: int, scene_cut: np.ndarray,
                       margin: float = 0.06) -> list[int]:
    """Uniformly sample inside the longest scene-cut-free span."""
    if T <= 1 or scene_cut.size == 0:
        return pick_interior(T, n)

    cut_idx = np.where(scene_cut.astype(bool))[0]
    starts = [0] + [int(i) + 1 for i in cut_idx]
    ends = [int(i) + 1 for i in cut_idx] + [T]
    spans = [(s, e) for s, e in zip(starts, ends) if e > s]
    if not spans:
        return pick_interior(T, n)

    s, e = max(spans, key=lambda x: x[1] - x[0])
    length = e - s
    if length <= max(2, n // 2):
        return pick_interior(T, n)

    lo = s + margin * (length - 1)
    hi = e - 1 - margin * (length - 1)
    if hi < lo:
        lo, hi = s, e - 1
    return [int(round(x)) for x in np.linspace(lo, hi, n)]


def select_slots(enc: dict, ts: list[int], n_slots: int,
                 slot_ids: list[int] | None, metric: str) -> list[int]:
    K = enc["attn_slot"].shape[1]
    if slot_ids:
        return [s for s in slot_ids if 0 <= s < K]
    if n_slots <= 0 or n_slots >= K:
        return list(range(K))
    if metric == "compact":
        attn = enc["attn_norm"][ts] + 1e-8
        entropy = -(attn * np.log(attn)).sum(axis=-1) / np.log(attn.shape[-1])
        compact = 1.0 - entropy
        visible = enc["p_vis"][ts]
        scores = (visible * compact).mean(axis=0)
    else:
        scores = enc["p_vis"][ts].mean(axis=0)
    order = np.argsort(scores)[::-1]
    return [int(s) for s in order[:n_slots]]


def render_video(axmat, model, video_path, num_frames, image_size, n_show,
                 n_slots, slot_ids, select_metric, sample_mode, device,
                 row_prefix: str, show_titles: bool, mask_style: str,
                 mass_fraction: float):
    frames_u8, x, cut = load_frames(video_path, num_frames, image_size, device)
    enc = encode(model, x, cut)
    if sample_mode == "longest_scene":
        ts = pick_longest_scene(
            frames_u8.shape[0], n_show, cut[0].detach().cpu().numpy())
    else:
        ts = pick_interior(frames_u8.shape[0], n_show)
    slots = select_slots(enc, ts, n_slots, slot_ids, select_metric)

    for i, t in enumerate(ts):
        ax = axmat[i, 0]
        ax.imshow(frames_u8[t])
        ax.text(
            0.04, 0.92, time_label(t, frames_u8.shape[0]),
            transform=ax.transAxes, ha="left", va="top",
            fontsize=7.2, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#202124",
                      edgecolor="none", alpha=0.78),
        )
        style_axes_off(ax)
        if show_titles and i == 0:
            ax.set_title("Frame", fontsize=8.0)

        for j, k in enumerate(slots):
            ax = axmat[i, j + 1]
            color = hex2rgb(PALETTE[k % len(PALETTE)])
            if mask_style == "clean":
                panel = clean_attention_overlay(
                    frames_u8[t], enc["attn_norm"][t, k], color,
                    mass_fraction=mass_fraction)
            else:
                panel = attention_overlay(
                    frames_u8[t], enc["attn_slot"][t, k], color)
            ax.imshow(panel)
            style_axes_off(ax)
            if show_titles and i == 0:
                ax.set_title(f"S{k}", fontsize=8.0)
    return len(slots)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--n_show", type=int, default=4,
                    help="sampled frames per video")
    ap.add_argument("--n_slots", type=int, default=11,
                    help="slot columns to show; <=0 means all slots")
    ap.add_argument("--select_metric", choices=["presence", "compact"],
                    default="compact",
                    help="how to select slots when --n_slots is smaller than K")
    ap.add_argument("--sample_mode", choices=["global", "longest_scene"],
                    default="longest_scene",
                    help="sample frames globally or inside the longest scene")
    ap.add_argument("--mask_style", choices=["clean", "soft"], default="clean",
                    help="render high-mass clean masks or soft heatmaps")
    ap.add_argument("--mass_fraction", type=float, default=0.70,
                    help="attention mass retained by clean masks")
    ap.add_argument("--slot_ids", nargs="*", type=int, default=None,
                    help="optional explicit raw slot ids")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="paper_figs/out/fig_slot_attention")
    args = ap.parse_args()

    set_paper_style()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.config, args.checkpoint, device)

    total_rows = len(args.videos) * args.n_show
    n_cols = 1 + (len(args.slot_ids) if args.slot_ids else args.n_slots)
    fig, axmat = plt.subplots(
        total_rows, n_cols,
        figsize=(0.76 * n_cols, 0.80 * total_rows),
    )
    if total_rows == 1:
        axmat = axmat[None, :]

    r = 0
    for i, vp in enumerate(args.videos):
        label = f"Video {chr(ord('A') + i)}"
        print(f"{label}: {vp}")
        used = render_video(
            axmat[r:r + args.n_show], model, vp, args.num_frames,
            args.image_size, args.n_show, args.n_slots, args.slot_ids,
            args.select_metric, args.sample_mode, device, row_prefix=label,
            show_titles=(i == 0), mask_style=args.mask_style,
            mass_fraction=args.mass_fraction,
        )
        if used + 1 < n_cols:
            for rr in range(r, r + args.n_show):
                for cc in range(used + 1, n_cols):
                    axmat[rr, cc].axis("off")
        r += args.n_show

    fig.subplots_adjust(wspace=0.025, hspace=0.06)
    savefig(fig, args.out)


if __name__ == "__main__":
    main()
