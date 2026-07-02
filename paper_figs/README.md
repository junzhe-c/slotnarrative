# paper_figs — final paper visualization code

Self-contained scripts that produce the qualitative figures for the paper.
Everything reuses the existing pipeline (`load_vqa_model`, `load_video`,
`model.encode_video`) — run from the repo root on a GPU box with the final
Stage-3 checkpoint. Each script writes `<out>.pdf` (paper) + `<out>.png`
(preview) under `paper_figs/out/`.

| Script | Paper figure | Needs |
|---|---|---|
| `fig_slot_grid.py` | Slot-attention grid: success rows + optional fragmentation row | ckpt + a few videos |
| `fig_reid_strip.py` | Re-ID strip: same instance across occlusion/cut, with a *w/o memory (slot-index)* contrast row | ckpt + one video with occlusion or cut |
| `fig_qa_examples.py` | Qualitative QA cards: overlays + Q + GT + our answer (+ baseline) | ckpt + eval jsonl + test videos |
| `fig_failure_cases.py` | Failure cases (Temporal/Spatial + hand-picked frag error) | ckpt + **scored** jsonl + test videos |

Common conventions (see `common.py`): fixed CVD-safe instance palette assigned
by first appearance (stable colors across time within a figure); segmentation
by argmax over the slot-competitive attention (`attention_slot`, sum_k=1)
mapped through `object_index_map`, masked by `p_visible > 0.5`.

## Quick start

```bash
CKPT=outputs/<final_stage3>/checkpoints/best.ckpt
VID_DIR=/path/to/activitynet_test_videos
PRED=outputs/eval/activitynet.scored.jsonl   # scored = has judge pred/score

# 1. slot grid (pick 3 clean-object videos + 1 fragmentation example)
python paper_figs/fig_slot_grid.py --checkpoint $CKPT \
  --videos $VID_DIR/v_A.mp4 $VID_DIR/v_B.mp4 $VID_DIR/v_C.mp4 \
  --fragment_video $VID_DIR/v_frag.mp4

# 2. re-ID strip (auto-finds the longest visible->gap->visible instance)
python paper_figs/fig_reid_strip.py --checkpoint $CKPT \
  --video $VID_DIR/v_occlusion.mp4

# 3. QA examples (one correct case each for Number/Color/Location by default)
python paper_figs/fig_qa_examples.py --checkpoint $CKPT \
  --pred_file $PRED --video_dir $VID_DIR

# 4. failure cases (Temporal + Spatial wrong answers; add a frag case by id)
python paper_figs/fig_failure_cases.py --checkpoint $CKPT \
  --scored_file $PRED --video_dir $VID_DIR --extra_ids <frag_qid>
```

Tips
- Success rows: prefer large foreground objects (people/animals) — cleanest slots.
- `fig_reid_strip.py` prints the chosen instance id; rerun with `--instance_id`
  to pick a nicer one.
- `fig_qa_examples.py --question_ids ...` for hand-picked cases once you know
  which qualitative stories you want to tell.
