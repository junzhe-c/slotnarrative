#!/usr/bin/env python3
"""Paper Fig: memory-bank re-ID contrast.

The figure is deliberately simple:
  row 1: Memory Bank output keeps the same persistent instance id before and
         after an invisible gap.
  row 2: Raw slot identity changes across the same gap, showing what would
         happen without memory.

Usage:
    python paper_figs/fig_reid_strip.py \
        --config configs/stage3_vqa.yaml \
        --checkpoint outputs/stage3_.../checkpoints/best.ckpt \
        --video path/to/video.mp4 \
        --instance_id 5 \
        --out paper_figs/out/fig_reid_memory_contrast
"""
from __future__ import annotations

import argparse
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyBboxPatch

from common import (BAD_COLOR, PALETTE, TEXT_DARK, TEXT_MUTED,
                    VIS_THR, clean_instance_grid,
                    clean_slot_grid_for_instance, encode, hex2rgb, load_frames,
                    load_model, overlay_smooth, savefig, set_paper_style,
                    style_axes_off, time_label, tone_map)


def presence_spans(iid: np.ndarray, p_vis: np.ndarray, uid: int) -> np.ndarray:
    return ((iid == uid) & (p_vis > VIS_THR)).any(axis=1)


def find_gap_instance(iid: np.ndarray, p_vis: np.ndarray, min_gap: int
                      ) -> Optional[Tuple[int, int, int]]:
    best = None
    for uid in np.unique(iid[iid >= 0]):
        vis = presence_spans(iid, p_vis, int(uid))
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
                    if best is None or (t - g0) > best[3]:
                        best = (int(uid), g0, t, t - g0)
            else:
                t += 1
    if best is None:
        return None
    return best[0], best[1], best[2]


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


def pick_boundary_frames(vis: np.ndarray, g0: int, g1: int) -> Tuple[int, int]:
    before = np.where(vis[:g0])[0]
    after = np.where(vis[g1:])[0] + g1
    if len(before) == 0 or len(after) == 0:
        raise RuntimeError("cannot find visible frames on both sides of the gap")
    return int(before[-1]), int(after[0])


def validate_frame(iid: np.ndarray, p_vis: np.ndarray, uid: int, t: int):
    if not ((iid[t] == uid) & (p_vis[t] > VIS_THR)).any():
        raise ValueError(f"frame {t} does not visibly contain instance id {uid}")


def draw_gap_card(ax, title: str, body: str, color: str):
    style_axes_off(ax)
    box = FancyBboxPatch(
        (0.07, 0.20), 0.86, 0.60,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        transform=ax.transAxes,
        facecolor="#f5f7fa",
        edgecolor="#d6d9de",
        linewidth=0.9,
    )
    ax.add_patch(box)
    ax.text(0.5, 0.62, title, ha="center", va="center",
            transform=ax.transAxes, color=color, fontsize=8.9,
            fontweight="bold")
    ax.text(0.5, 0.38, body, ha="center", va="center",
            transform=ax.transAxes, color=TEXT_MUTED, fontsize=7.5,
            linespacing=1.25)


def put_corner_label(ax, text: str, color: str):
    ax.text(
        0.97, 0.05, text, transform=ax.transAxes,
        ha="right", va="bottom", color=TEXT_DARK, fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white",
                  edgecolor=color, linewidth=1.1, alpha=0.90),
    )


def crop_box_for_mask(id_map: np.ndarray, ids: set[int], image_shape: Tuple[int, int],
                      min_frac: float = 0.70, pad_frac: float = 0.75
                      ) -> Tuple[int, int, int, int]:
    """Square crop around a low-res target mask, returned as x0,y0,x1,y1."""
    H, W = image_shape
    coords = np.argwhere(np.isin(id_map, list(ids)))
    if len(coords) == 0:
        return 0, 0, W, H
    side = id_map.shape[0]
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    scale_y, scale_x = H / side, W / side
    x0, x1 = x0 * scale_x, x1 * scale_x
    y0, y1 = y0 * scale_y, y1 * scale_y
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box_side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad_frac)
    box_side = max(box_side, min(H, W) * min_frac)
    box_side = min(box_side, min(H, W))
    x0 = int(round(np.clip(cx - box_side / 2, 0, W - box_side)))
    y0 = int(round(np.clip(cy - box_side / 2, 0, H - box_side)))
    return x0, y0, int(round(x0 + box_side)), int(round(y0 + box_side))


def crop_image(img: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


def small_row_label(ax, text: str):
    ax.text(
        0.02, 0.97, text, transform=ax.transAxes,
        ha="left", va="top", color=TEXT_DARK, fontsize=7.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                  edgecolor="none", alpha=0.82),
    )


def draw_arrow_axis(ax, title: str, body: str, color: str):
    style_axes_off(ax)
    ax.annotate(
        "", xy=(0.94, 0.50), xytext=(0.06, 0.50),
        arrowprops=dict(arrowstyle="->", lw=1.7, color=color),
        xycoords=ax.transAxes,
    )
    ax.text(0.5, 0.68, title, transform=ax.transAxes, ha="center",
            va="center", color=color, fontsize=8.4, fontweight="bold")
    ax.text(0.5, 0.32, body, transform=ax.transAxes, ha="center",
            va="center", color=TEXT_MUTED, fontsize=7.4, linespacing=1.15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--instance_id", type=int, default=None)
    ap.add_argument("--min_gap", type=int, default=5)
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--crop_target", action="store_true",
                    help="crop image panels around the highlighted instance")
    ap.add_argument("--compact", action="store_true",
                    help="use compact arrow layout instead of explanatory cards")
    ap.add_argument("--no_tone_map", action="store_true",
                    help="show raw video colors without display normalization")
    ap.add_argument("--before_frame", type=int, default=None,
                    help="override the selected visible frame before the gap")
    ap.add_argument("--after_frame", type=int, default=None,
                    help="override the selected visible frame after the gap")
    ap.add_argument("--out", default="paper_figs/out/fig_reid_memory_contrast")
    args = ap.parse_args()

    set_paper_style()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.config, args.checkpoint, device)
    frames_u8, x, cut = load_frames(args.video, args.num_frames, args.image_size, device)
    enc = encode(model, x, cut)
    T = frames_u8.shape[0]

    if args.instance_id is not None:
        uid = args.instance_id
        found_gap = find_gap_for_uid(enc["iid"], enc["p_vis"], uid, args.min_gap)
        assert found_gap is not None, (
            f"instance_id={uid} has no visible->gap->visible gap with "
            f"min_gap={args.min_gap}; try another uid or smaller --min_gap.")
        g0, g1 = found_gap
    else:
        found = find_gap_instance(enc["iid"], enc["p_vis"], args.min_gap)
        assert found is not None, (
            "No visible->gap->visible instance found; try --min_gap smaller "
            "or set --instance_id.")
        uid, g0, g1 = found
    vis = presence_spans(enc["iid"], enc["p_vis"], uid)
    t_before, t_after = pick_boundary_frames(vis, g0, g1)
    if args.before_frame is not None:
        validate_frame(enc["iid"], enc["p_vis"], uid, args.before_frame)
        t_before = args.before_frame
    if args.after_frame is not None:
        validate_frame(enc["iid"], enc["p_vis"], uid, args.after_frame)
        t_after = args.after_frame
    print(f"target uid={uid}, before={t_before}, gap=[{g0},{g1}), after={t_after}, T={T}")

    inst_grids = clean_instance_grid(
        enc["attn_norm"], enc["iid"], enc["p_vis"],
        mass_fraction=0.55, min_area=3, keep_largest=1)
    slot_grids, slot_ids = clean_slot_grid_for_instance(
        enc["attn_norm"], enc["iid"], enc["p_vis"], uid,
        mass_fraction=0.55, min_area=3, keep_largest=1)
    mem_color = hex2rgb(PALETTE[0])
    target_color = {uid: mem_color}
    slot_colors = {k: hex2rgb(PALETTE[k % len(PALETTE)])
                   for k in range(enc["attn_slot"].shape[1])}
    slot_before = int(slot_ids[t_before])
    slot_after = int(slot_ids[t_after])

    frame_before = frames_u8[t_before] if args.no_tone_map else tone_map(frames_u8[t_before])
    frame_after = frames_u8[t_after] if args.no_tone_map else tone_map(frames_u8[t_after])
    before_box = crop_box_for_mask(
        np.where(inst_grids[t_before] == uid, uid, -1),
        {uid}, frame_before.shape[:2])
    after_box = crop_box_for_mask(
        np.where(inst_grids[t_after] == uid, uid, -1),
        {uid}, frame_after.shape[:2])

    fig = plt.figure(figsize=(5.75, 3.25) if args.compact else (6.45, 3.55))
    gs = fig.add_gridspec(2, 3, hspace=0.14, wspace=0.055,
                          width_ratios=[1.0, 0.36 if args.compact else 0.92, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    img = overlay_smooth(frame_before, inst_grids[t_before], target_color,
                         alpha=0.70, only_ids=[uid])
    if args.crop_target:
        img = crop_image(img, before_box)
    ax.imshow(img)
    ax.set_title(f"Before gap ({time_label(t_before, T)})", fontsize=8.4)
    if not args.compact:
        small_row_label(ax, "Memory Bank")
    put_corner_label(ax, f"ID {uid}", PALETTE[0])
    style_axes_off(ax)

    ax = fig.add_subplot(gs[0, 1])
    if args.compact:
        draw_arrow_axis(
            ax, f"ID {uid} -> ID {uid}",
            f"memory keeps record\nthrough frames {g0}-{g1 - 1}",
            PALETTE[0],
        )
    else:
        draw_gap_card(
            ax,
            f"Memory keeps ID {uid}",
            f"invisible frames {g0}-{g1 - 1}\nobject record is not discarded",
            PALETTE[0],
        )

    ax = fig.add_subplot(gs[0, 2])
    img = overlay_smooth(frame_after, inst_grids[t_after], target_color,
                         alpha=0.70, only_ids=[uid])
    if args.crop_target:
        img = crop_image(img, after_box)
    ax.imshow(img)
    ax.set_title(f"After reappears ({time_label(t_after, T)})", fontsize=8.4)
    put_corner_label(ax, f"ID {uid}", PALETTE[0])
    style_axes_off(ax)

    ax = fig.add_subplot(gs[1, 0])
    img = overlay_smooth(frame_before, slot_grids[t_before], slot_colors,
                         alpha=0.64)
    if args.crop_target:
        img = crop_image(img, before_box)
    ax.imshow(img)
    if not args.compact:
        small_row_label(ax, "Raw slot")
    put_corner_label(ax, f"slot {slot_before}", PALETTE[slot_before % len(PALETTE)])
    style_axes_off(ax)

    ax = fig.add_subplot(gs[1, 1])
    if args.compact:
        draw_arrow_axis(
            ax, f"slot {slot_before} -> slot {slot_after}",
            "raw slots split\nidentity",
            BAD_COLOR if slot_before != slot_after else TEXT_MUTED,
        )
    else:
        draw_gap_card(
            ax,
            "Raw slot changes",
            f"without memory:\nslot {slot_before} -> slot {slot_after}\nidentity would split",
            BAD_COLOR if slot_before != slot_after else TEXT_MUTED,
        )

    ax = fig.add_subplot(gs[1, 2])
    img = overlay_smooth(frame_after, slot_grids[t_after], slot_colors,
                         alpha=0.64)
    if args.crop_target:
        img = crop_image(img, after_box)
    ax.imshow(img)
    put_corner_label(ax, f"slot {slot_after}", PALETTE[slot_after % len(PALETTE)])
    style_axes_off(ax)
    fig.subplots_adjust(left=0.025, right=0.99, top=0.93, bottom=0.035)
    savefig(fig, args.out)


if __name__ == "__main__":
    main()
