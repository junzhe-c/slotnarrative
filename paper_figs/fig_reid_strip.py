#!/usr/bin/env python3
"""Paper Fig: re-ID strip — the same instance recovered across an occlusion or
a scene cut, with a with/without-memory contrast.

Top row    : frames around the visibility gap, TARGET instance highlighted
             (same color before/after the gap = identity preserved by memory).
Middle bar : presence timeline for the target instance (solid spans = visible,
             dashed bridge = gap, red ticks = scene cuts, "re-ID" label).
Bottom row : the SAME frames colored by RAW SLOT INDEX (the w/o-memory
             identity) — the object typically changes slot after the gap, so
             the color changes: this is what identity would look like without
             the memory bank. No retraining needed for this contrast.

The target instance is auto-selected: the visible->gap->visible instance with
the longest gap (>= --min_gap frames); override with --instance_id.

Usage:
    python paper_figs/fig_reid_strip.py \
        --config configs/stage3_vqa.yaml \
        --checkpoint outputs/stage3_.../checkpoints/best.ckpt \
        --video path/to/video.mp4 \
        --out paper_figs/out/fig_reid_strip
"""
from __future__ import annotations

import argparse
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (PALETTE, encode, hex2rgb, instance_id_grid, load_frames,
                    load_model, overlay, savefig, slot_index_grid,
                    style_axes_off, VIS_THR)


def presence_spans(iid: np.ndarray, p_vis: np.ndarray, uid: int) -> np.ndarray:
    """(T,) bool — is instance `uid` visible at t (any slot)."""
    return ((iid == uid) & (p_vis > VIS_THR)).any(axis=1)


def find_gap_instance(iid: np.ndarray, p_vis: np.ndarray, min_gap: int
                      ) -> Optional[Tuple[int, int, int]]:
    """Return (uid, gap_start, gap_end) with the longest visible->gap->visible
    gap of length >= min_gap. gap_end = first visible frame after the gap."""
    best = None
    for uid in np.unique(iid[iid >= 0]):
        vis = presence_spans(iid, p_vis, int(uid))
        t = 0
        T = len(vis)
        while t < T:
            if vis[t]:
                # walk to end of visible span
                while t < T and vis[t]:
                    t += 1
                g0 = t
                while t < T and not vis[t]:
                    t += 1
                if t < T and (t - g0) >= min_gap:  # visible again after gap
                    if best is None or (t - g0) > best[3]:
                        best = (int(uid), g0, t, t - g0)
            else:
                t += 1
    if best is None:
        return None
    return best[0], best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--instance_id", type=int, default=None,
                    help="override auto gap-instance selection")
    ap.add_argument("--min_gap", type=int, default=5)
    ap.add_argument("--n_show", type=int, default=6, help="frames in the strip")
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="paper_figs/out/fig_reid_strip")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.config, args.checkpoint, device)
    frames_u8, x, cut = load_frames(args.video, args.num_frames, args.image_size, device)
    enc = encode(model, x, cut)
    T = frames_u8.shape[0]
    cut_np = cut[0].cpu().numpy()

    if args.instance_id is not None:
        uid = args.instance_id
        vis = presence_spans(enc["iid"], enc["p_vis"], uid)
        gaps = np.where(~vis)[0]
        g0, g1 = (int(gaps[0]), int(gaps[-1]) + 1) if len(gaps) else (T // 2, T // 2 + 1)
    else:
        found = find_gap_instance(enc["iid"], enc["p_vis"], args.min_gap)
        assert found is not None, (
            "No visible->gap->visible instance found; try --min_gap smaller "
            "or a video with occlusion/cuts, or set --instance_id.")
        uid, g0, g1 = found
    print(f"target instance uid={uid}, gap=[{g0},{g1})  (T={T})")

    # frames: before / around / after the gap
    before = np.linspace(max(0, g0 - 12), g0 - 1, args.n_show // 2).round().astype(int)
    after = np.linspace(g1, min(T - 1, g1 + 12), args.n_show - len(before)).round().astype(int)
    ts: List[int] = sorted(set(before.tolist() + after.tolist()))

    inst_grids = instance_id_grid(enc["attn_slot"], enc["iid"], enc["p_vis"])
    slot_grids = slot_index_grid(enc["attn_slot"])
    target_color = {uid: hex2rgb(PALETTE[0])}
    slot_colors = {k: hex2rgb(PALETTE[k % len(PALETTE)]) for k in range(enc["attn_slot"].shape[1])}

    n = len(ts)
    fig = plt.figure(figsize=(2.0 * n, 5.6))
    gs = fig.add_gridspec(3, n, height_ratios=[2.2, 0.55, 2.2], hspace=0.25)

    # top: memory identity (target instance highlighted, same color across gap)
    for j, t in enumerate(ts):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(overlay(frames_u8[t], inst_grids[t], target_color, alpha=0.55,
                          only_ids=[uid]))
        ax.set_title(f"t={t}", fontsize=9)
        if j == 0:
            ax.set_ylabel("with memory\n(instance id)", fontsize=9)
        style_axes_off(ax)

    # middle: presence timeline
    axt = fig.add_subplot(gs[1, :])
    vis = presence_spans(enc["iid"], enc["p_vis"], uid)
    axt.set_xlim(0, T - 1); axt.set_ylim(0, 1)
    c = PALETTE[0]
    t0 = None
    for t in range(T):
        if vis[t] and t0 is None:
            t0 = t
        if (not vis[t] or t == T - 1) and t0 is not None:
            t_end = t if not vis[t] else t + 1
            axt.axhspan(0.35, 0.65, xmin=t0 / (T - 1), xmax=t_end / (T - 1),
                        color=c)
            t0 = None
    axt.plot([g0, g1], [0.5, 0.5], ls="--", lw=1.4, color=c)
    axt.text((g0 + g1) / 2, 0.82, "re-ID", ha="center", fontsize=10,
             color=c, fontweight="bold")
    for tc in np.where(cut_np)[0]:
        axt.axvline(tc + 0.5, color="#e34948", lw=1.2, ls=":", ymin=0.15, ymax=0.85)
    if cut_np.any():
        axt.text(np.where(cut_np)[0][0] + 1.5, 0.1, "scene cut", fontsize=8,
                 color="#e34948")
    axt.set_yticks([]); axt.set_xlabel("frame", fontsize=9)
    for s in ("top", "left", "right"):
        axt.spines[s].set_visible(False)

    # bottom: w/o memory identity = raw slot index (color changes across gap)
    for j, t in enumerate(ts):
        ax = fig.add_subplot(gs[2, j])
        ax.imshow(overlay(frames_u8[t], slot_grids[t], slot_colors, alpha=0.45))
        if j == 0:
            ax.set_ylabel("w/o memory\n(slot index)", fontsize=9)
        style_axes_off(ax)

    savefig(fig, args.out)


if __name__ == "__main__":
    main()
