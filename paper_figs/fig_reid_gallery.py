#!/usr/bin/env python3
"""Paper Fig: multi-example memory re-ID gallery.

Each row is one re-ID event. The row shows several visible frames before the
gap, a compact gap marker, and several visible frames after the object
reappears. The highlighted color is tied to the persistent Memory Bank
instance id; the gap marker reports how raw slot identity changes without
memory.

Usage:
    python paper_figs/fig_reid_gallery.py \
      --config configs/stage3_vqa.yaml \
      --checkpoint checkpoints/epoch02.ckpt \
      --case video1.mp4 6 5 Basketball \
      --case video2.mp4 5 5 Outdoor \
      --out paper_figs/out/fig_reid_gallery
"""
from __future__ import annotations

import argparse
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (BAD_COLOR, PALETTE, TEXT_DARK, TEXT_MUTED, VIS_THR,
                    clean_instance_grid, clean_slot_grid_for_instance, encode,
                    hex2rgb, load_frames, load_model, overlay_smooth, savefig,
                    set_paper_style, style_axes_off, time_label, tone_map)


def presence_spans(iid: np.ndarray, p_vis: np.ndarray, uid: int) -> np.ndarray:
    return ((iid == uid) & (p_vis > VIS_THR)).any(axis=1)


def find_gap_for_uid(iid: np.ndarray, p_vis: np.ndarray, uid: int,
                     min_gap: int) -> Optional[Tuple[int, int]]:
    vis = presence_spans(iid, p_vis, uid)
    best = None
    t = 0
    T = len(vis)
    while t < T:
        if vis[t]:
            while t < T and vis[t]:
                t += 1
            g0 = t
            while t < T and not vis[t]:
                t += 1
            if t < T and (t - g0) >= min_gap:
                if best is None or (t - g0) > (best[1] - best[0]):
                    best = (g0, t)
        else:
            t += 1
    return best


def sample_visible(vis: np.ndarray, start: int, stop: int, n: int,
                   prefer_end: bool) -> List[int]:
    frames = np.where(vis[start:stop])[0] + start
    if len(frames) == 0:
        return []
    if len(frames) <= n:
        return frames.astype(int).tolist()
    span = frames[-max(n * 3, n):] if prefer_end else frames[:max(n * 3, n)]
    picks = np.linspace(0, len(span) - 1, n).round().astype(int)
    return span[picks].astype(int).tolist()


def slot_at(slot_ids: np.ndarray, t: int) -> int:
    return int(slot_ids[t]) if 0 <= t < len(slot_ids) else -1


def draw_label(ax, text: str, loc: str = "tl", color: str = TEXT_DARK):
    x = 0.03 if "l" in loc else 0.97
    y = 0.95 if "t" in loc else 0.06
    ax.text(
        x, y, text, transform=ax.transAxes,
        ha="left" if "l" in loc else "right",
        va="top" if "t" in loc else "bottom",
        fontsize=7.0, color=color, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white",
                  edgecolor="none", alpha=0.84),
    )


def draw_gap(ax, uid: int, g0: int, g1: int, sb: int, sa: int):
    style_axes_off(ax)
    ax.set_facecolor("#f6f8fb")
    ax.text(0.5, 0.72, f"ID {uid} kept", transform=ax.transAxes,
            ha="center", va="center", color="#2a78d6",
            fontsize=7.3, fontweight="bold")
    ax.text(0.5, 0.54, f"gap {g0}-{g1 - 1}", transform=ax.transAxes,
            ha="center", va="center", color=TEXT_MUTED, fontsize=7.0)
    ax.annotate(
        "", xy=(0.82, 0.32), xytext=(0.18, 0.32),
        xycoords=ax.transAxes,
        arrowprops=dict(arrowstyle="->", lw=1.25, color=BAD_COLOR),
    )
    ax.text(0.5, 0.17, f"slot {sb}->{sa}", transform=ax.transAxes,
            ha="center", va="center", color=BAD_COLOR,
            fontsize=7.0, fontweight="bold")


def draw_id_border(ax, color: np.ndarray):
    rgb = np.clip(color / 255.0, 0.0, 1.0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.15)
        spine.set_edgecolor(rgb)


def render_case(axrow, model, case, args, row_idx: int):
    video_path, uid_s, min_gap_s, label = case
    uid = int(uid_s)
    min_gap = int(min_gap_s)
    frames_u8, x, cut = load_frames(video_path, args.num_frames,
                                    args.image_size, args.device_obj)
    enc = encode(model, x, cut)
    T = frames_u8.shape[0]
    found = find_gap_for_uid(enc["iid"], enc["p_vis"], uid, min_gap)
    assert found is not None, (
        f"{label}: instance {uid} has no visible->gap->visible gap "
        f"with min_gap={min_gap}")
    g0, g1 = found
    vis = presence_spans(enc["iid"], enc["p_vis"], uid)
    before = sample_visible(vis, 0, g0, args.n_before, prefer_end=True)
    after = sample_visible(vis, g1, T, args.n_after, prefer_end=False)
    assert before and after, f"{label}: no visible frames around gap"

    inst_grids = clean_instance_grid(
        enc["attn_norm"], enc["iid"], enc["p_vis"],
        mass_fraction=args.mass_fraction, min_area=3, keep_largest=1)
    _, slot_ids = clean_slot_grid_for_instance(
        enc["attn_norm"], enc["iid"], enc["p_vis"], uid,
        mass_fraction=args.mass_fraction, min_area=3, keep_largest=1)

    color = hex2rgb(PALETTE[row_idx % len(PALETTE)])
    target_color = {uid: color}
    display_ts = before + after
    sb = slot_at(slot_ids, before[-1])
    sa = slot_at(slot_ids, after[0])

    if len(before) < args.n_before:
        before = [None] * (args.n_before - len(before)) + before
    if len(after) < args.n_after:
        after = after + [None] * (args.n_after - len(after))
    cols = before[:args.n_before] + ["gap"] + after[:args.n_after]
    for j, t in enumerate(cols):
        ax = axrow[j]
        if t == "gap":
            draw_gap(ax, uid, g0, g1, sb, sa)
            continue
        if t is None:
            style_axes_off(ax)
            continue
        frame = frames_u8[t] if args.no_tone_map else tone_map(frames_u8[t])
        img = overlay_smooth(frame, inst_grids[t], target_color,
                             alpha=args.overlay_alpha, only_ids=[uid])
        ax.imshow(img)
        style_axes_off(ax)
        draw_id_border(ax, color)
        draw_label(ax, time_label(t, T), "tl")
        draw_label(ax, f"ID {uid}", "br", color=TEXT_DARK)
        if j == 0:
            draw_label(ax, label, "bl", color=TEXT_DARK)

    print(f"{label}: uid={uid}, gap=[{g0},{g1}), "
          f"frames={display_ts}, raw_slot={sb}->{sa}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--case", nargs=4, action="append", required=True,
                    metavar=("VIDEO", "UID", "MIN_GAP", "LABEL"))
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--n_before", type=int, default=3)
    ap.add_argument("--n_after", type=int, default=3)
    ap.add_argument("--mass_fraction", type=float, default=0.55)
    ap.add_argument("--overlay_alpha", type=float, default=0.42)
    ap.add_argument("--no_tone_map", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="paper_figs/out/fig_reid_gallery")
    args = ap.parse_args()

    set_paper_style()
    args.device_obj = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.config, args.checkpoint, args.device_obj)

    n_rows = len(args.case)
    n_cols = args.n_before + 1 + args.n_after
    fig, axmat = plt.subplots(
        n_rows, n_cols,
        figsize=(1.18 * n_cols, 1.18 * n_rows),
        gridspec_kw={"width_ratios": [1] * args.n_before + [0.56] +
                      [1] * args.n_after},
    )
    if n_rows == 1:
        axmat = axmat[None, :]

    for i, case in enumerate(args.case):
        render_case(axmat[i], model, case, args, i)

    fig.subplots_adjust(left=0.012, right=0.994, top=0.985, bottom=0.025,
                        wspace=0.035, hspace=0.08)
    savefig(fig, args.out)


if __name__ == "__main__":
    main()
