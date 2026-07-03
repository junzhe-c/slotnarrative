#!/usr/bin/env python3
"""Paper Fig: qualitative ActivityNet-QA examples — frames with instance
overlays + question + GT + our prediction (optionally a baseline's).

Cases are pulled from an existing eval predictions file (the jsonl written by
scripts/eval_videollava_qa.py: {question_id, video_name, question, gt_answer,
pred_answer, answer_type}) — no live generation needed. Select cases either by
--question_ids or by --types (picks the first correct case per type when a
scored file with judge verdicts is given).

Usage:
    python paper_figs/fig_qa_examples.py \
        --config configs/stage3_vqa.yaml \
        --checkpoint outputs/stage3_.../checkpoints/best.ckpt \
        --pred_file outputs/eval/activitynet.scored.jsonl \
        --video_dir /path/to/activitynet_test_videos \
        --question_ids 123 456 789 \
        [--baseline_file outputs/eval_baseline/activitynet.jsonl] \
        --out paper_figs/out/fig_qa_examples
"""
from __future__ import annotations

import argparse
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (BAD_COLOR, OK_COLOR, TEXT_DARK, TEXT_MUTED, TYPE_NAMES,
                    clean_instance_grid, color_map_for_ids, encode, find_video,
                    load_frames, load_model, pick_uniform, read_jsonl,
                    savefig, set_paper_style, style_axes_off, time_label,
                    wrap_line, overlay_smooth)


def is_correct(rec: dict) -> Optional[bool]:
    """Judge verdict if the file is a scored jsonl; None if unscored."""
    p = rec.get("pred")
    if isinstance(p, str) and p.lower() in ("yes", "no"):
        return p.lower() == "yes"
    return None


def select_cases(rows: List[dict], question_ids: Optional[List[str]],
                 types: Optional[List[int]], want_correct: Optional[bool],
                 n_cases: int) -> List[dict]:
    if question_ids:
        wanted = {str(q) for q in question_ids}
        return [r for r in rows if str(r.get("question_id")) in wanted][:n_cases]
    out: List[dict] = []
    types = types if types else sorted({int(r.get("answer_type", -1)) for r in rows
                                        if r.get("answer_type") is not None})
    for ty in types:
        for r in rows:
            if int(r.get("answer_type", -1)) != ty:
                continue
            ok = is_correct(r)
            if want_correct is not None and ok is not None and ok != want_correct:
                continue
            out.append(r)
            break
        if len(out) >= n_cases:
            break
    return out[:n_cases]


def render_cards(cases: List[dict], model, video_dir: str, num_frames: int,
                 image_size: int, n_show: int, device, out_stem: str,
                 baseline: Optional[Dict[str, str]] = None,
                 mark_wrong: bool = False):
    """One row per case: n_show overlay frames + a text panel."""
    n_rows = len(cases)
    n_cols = n_show + 1
    fig, axmat = plt.subplots(n_rows, n_cols,
                              figsize=(1.9 * n_show + 3.9, 2.0 * n_rows),
                              gridspec_kw={"width_ratios": [1] * n_show + [1.85]})
    if n_rows == 1:
        axmat = axmat[None, :]

    for i, rec in enumerate(cases):
        vname = rec["video_name"]
        vpath = find_video(video_dir, vname)
        assert vpath is not None, f"video not found for {vname} in {video_dir}"
        print(f"case {i}: {vname}  [{TYPE_NAMES.get(int(rec.get('answer_type', -1)), '?')}]")

        frames_u8, x, cut = load_frames(vpath, num_frames, image_size, device)
        enc = encode(model, x, cut)
        grids = clean_instance_grid(enc["attn_norm"], enc["iid"], enc["p_vis"])
        colors = color_map_for_ids(grids)
        ts = pick_uniform(frames_u8.shape[0], n_show)

        for j, t in enumerate(ts):
            ax = axmat[i, j]
            ax.imshow(overlay_smooth(frames_u8[t], grids[t], colors, alpha=0.50))
            if i == 0:
                ax.set_title(time_label(t, frames_u8.shape[0]))
            style_axes_off(ax)

        # text panel
        ax = axmat[i, n_show]
        style_axes_off(ax)
        ty = TYPE_NAMES.get(int(rec.get("answer_type", -1)), "?")
        ok = is_correct(rec)
        wrong = (ok is False) or mark_wrong
        pred_color = BAD_COLOR if wrong else OK_COLOR
        status = "Wrong" if wrong else "Correct"
        lines = [
            (f"{ty} QA", TEXT_MUTED, 8.5, "bold"),
            ("Q: " + wrap_line(rec["question"], width=42, max_chars=170),
             TEXT_DARK, 9, "normal"),
            ("GT: " + wrap_line(str(rec.get("gt_answer", "")), width=42, max_chars=95),
             TEXT_MUTED, 8.8, "normal"),
            (f"Ours ({status}): " +
             wrap_line(str(rec.get("pred_answer", "")), width=36, max_chars=105),
             pred_color, 9, "bold"),
        ]
        if baseline is not None:
            b = baseline.get(str(rec.get("question_id")))
            if b is not None:
                lines.append(("Baseline: " + wrap_line(b, width=38, max_chars=105),
                              "#8f8e88", 8.5, "normal"))
        y = 0.92
        for txt, col, fs, fw in lines:
            ax.text(0.02, y, txt, transform=ax.transAxes, fontsize=fs,
                    color=col, fontweight=fw, va="top")
            y -= 0.13 + 0.065 * txt.count("\n")
    fig.subplots_adjust(wspace=0.04, hspace=0.08)
    savefig(fig, out_stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pred_file", required=True,
                    help="eval predictions jsonl (scored or unscored)")
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--question_ids", nargs="*", default=None)
    ap.add_argument("--types", nargs="*", type=int, default=[7, 4, 6],
                    help="ActivityNet type codes to sample from (default Number/Color/Location)")
    ap.add_argument("--n_cases", type=int, default=3)
    ap.add_argument("--n_show", type=int, default=4)
    ap.add_argument("--baseline_file", default=None,
                    help="optional second predictions jsonl for a baseline row")
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="paper_figs/out/fig_qa_examples")
    args = ap.parse_args()

    set_paper_style()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.config, args.checkpoint, device)
    rows = read_jsonl(args.pred_file)
    cases = select_cases(rows, args.question_ids, args.types,
                         want_correct=True, n_cases=args.n_cases)
    assert cases, "no cases selected — check --question_ids/--types/pred_file"

    baseline = None
    if args.baseline_file:
        baseline = {str(r.get("question_id")): r.get("pred_answer", "")
                    for r in read_jsonl(args.baseline_file)}

    render_cards(cases, model, args.video_dir, args.num_frames, args.image_size,
                 args.n_show, device, args.out, baseline=baseline)


if __name__ == "__main__":
    main()
