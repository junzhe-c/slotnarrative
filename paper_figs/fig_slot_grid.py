#!/usr/bin/env python3
"""Paper Fig: slot-attention grid (success examples, optional fragmentation row).

Rows = videos. Columns = [original mid frame | instance-colored overlays at n
uniformly-sampled timesteps]. Colors are per-instance and CONSISTENT across
time within a row, so the figure demonstrates both grouping quality and
temporal identity stability.

Honesty note: pass --fragment_video to append one background-fragmentation
failure row (we report frag~49% as a limitation; showing one such case makes
the qualitative figure credible).

Usage:
    python paper_figs/fig_slot_grid.py \
        --config configs/stage3_vqa.yaml \
        --checkpoint outputs/stage3_.../checkpoints/best.ckpt \
        --videos v1.mp4 v2.mp4 v3.mp4 \
        [--fragment_video vF.mp4] \
        --out paper_figs/out/fig_slot_grid
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import torch

from common import (encode, instance_id_grid, color_map_for_ids, load_frames,
                    load_model, overlay, pick_uniform, savefig, style_axes_off)


def render_row(axes, model, video_path, num_frames, image_size, n_show, device,
               row_label: str):
    frames_u8, x, cut = load_frames(video_path, num_frames, image_size, device)
    enc = encode(model, x, cut)
    grids = instance_id_grid(enc["attn_slot"], enc["iid"], enc["p_vis"])
    colors = color_map_for_ids(grids)
    ts = pick_uniform(frames_u8.shape[0], n_show)

    axes[0].imshow(frames_u8[ts[len(ts) // 2]])
    axes[0].set_ylabel(row_label, fontsize=9)
    style_axes_off(axes[0])
    axes[0].set_title("frame", fontsize=9)
    for j, t in enumerate(ts):
        ax = axes[j + 1]
        ax.imshow(overlay(frames_u8[t], grids[t], colors))
        ax.set_title(f"t={t}", fontsize=9)
        style_axes_off(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--videos", nargs="+", required=True, help="success-example videos")
    ap.add_argument("--fragment_video", default=None,
                    help="optional: one fragmentation failure row (honest limitation)")
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--n_show", type=int, default=4, help="overlay timesteps per row")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="paper_figs/out/fig_slot_grid")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.config, args.checkpoint, device)

    rows = [(v, chr(ord("a") + i)) for i, v in enumerate(args.videos)]
    if args.fragment_video:
        rows.append((args.fragment_video, "frag."))

    n_cols = args.n_show + 1
    fig, axmat = plt.subplots(len(rows), n_cols,
                              figsize=(2.1 * n_cols, 2.1 * len(rows)))
    if len(rows) == 1:
        axmat = axmat[None, :]
    for i, (vp, label) in enumerate(rows):
        print(f"row {label}: {vp}")
        render_row(axmat[i], model, vp, args.num_frames, args.image_size,
                   args.n_show, device, row_label=f"({label})")
    fig.tight_layout()
    savefig(fig, args.out)


if __name__ == "__main__":
    main()
