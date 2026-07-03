#!/usr/bin/env python3
"""Paper Fig: failure cases — strategically chosen so failures SUPPORT the
paper's diagnosis instead of just showing weakness:

  * Temporal / Spatial failures (types 2, 1): the per-type weak spots that our
    probe analysis attributes to object pooling discarding motion — each case
    is qualitative evidence for the limitation section.
  * Optionally one fragmentation-induced error (e.g. a miscount from background
    fragments polluting the inventory): pass its question_id via --extra_ids.

Requires a SCORED jsonl (judge fields pred/score present) so wrong answers can
be selected automatically.

Usage:
    python paper_figs/fig_failure_cases.py \
        --config configs/stage3_vqa.yaml \
        --checkpoint outputs/stage3_.../checkpoints/best.ckpt \
        --scored_file outputs/eval/activitynet.scored.jsonl \
        --video_dir /path/to/activitynet_test_videos \
        --out paper_figs/out/fig_failure_cases
"""
from __future__ import annotations

import argparse

import torch

from common import load_model, read_jsonl, set_paper_style
from fig_qa_examples import render_cards, select_cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--scored_file", required=True,
                    help="scored jsonl (must contain judge pred yes/no)")
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--types", nargs="*", type=int, default=[2, 1],
                    help="failure types to sample (default Temporal, Spatial)")
    ap.add_argument("--extra_ids", nargs="*", default=None,
                    help="hand-picked extra failure question_ids "
                         "(e.g. a fragmentation-induced miscount)")
    ap.add_argument("--n_cases", type=int, default=3)
    ap.add_argument("--n_show", type=int, default=4)
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="paper_figs/out/fig_failure_cases")
    args = ap.parse_args()

    set_paper_style()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.config, args.checkpoint, device)
    rows = read_jsonl(args.scored_file)

    cases = select_cases(rows, None, args.types, want_correct=False,
                         n_cases=args.n_cases)
    if args.extra_ids:
        cases += select_cases(rows, args.extra_ids, None, None,
                              n_cases=len(args.extra_ids))
    assert cases, "no failure cases selected — is the file scored (judge pred field)?"

    render_cards(cases, model, args.video_dir, args.num_frames, args.image_size,
                 args.n_show, device, args.out, mark_wrong=True)


if __name__ == "__main__":
    main()
