#!/usr/bin/env python3
"""
Probe: does the RAW SigLIP patch-grid sequence (no object pooling) carry usable
temporal structure — i.e., is Temporal/action recoverable via a per-frame patch
channel (patch bypass), or is it gone before any pooling?

Context / why this exact test
-----------------------------
Three probes so far established: slot vectors carry identity content but it is
anisotropy-hidden; the 64-d trajectory state and centroid-velocity are weak
(confounded); and the OBJECT-POOLED SigLIP appearance is temporally near-FLAT
(cos(t,t+20)≈0.90 vs cross-object floor≈0.65; per-object-centered frame-index
R²≈-0.38). Conclusion: motion is washed out at the *object-region pooling* step.

The open question this probe answers: is motion present in the RAW patch grid
(spatial layout kept, NO attention/object pooling) — the signal a per-frame
patch channel (a.k.a. patch bypass) would feed the LLM?

IMPORTANT about the prior patch-bypass result (-1.39pt): that run was trained
WITH LoRA. So the failure is NOT "the frozen LLM couldn't adapt to the new
tokens" — LoRA was active and it still hurt. The likely causes are (a) random-
init patch tokens injecting noise early in training, (b) a 4-frame *space-
leaning* design that was never aimed at temporal, and (c) possibly the raw patch
sequence having little temporal signal to begin with. This probe isolates (c),
the prerequisite: if even the raw grid is temporally flat, no patch channel
(however well initialized / temporally-leaning / LoRA-trained) can recover
Temporal — the limit is the sampling/content, not the architecture. If the raw
grid DOES carry temporal structure (clearly more than the object-pooled
appearance), then motion is lost at object pooling and a temporal-leaning patch
channel is worth building.

What it measures (mirrors probe_appearance_temporal so numbers are comparable;
run on the SAME videos/seed to compare directly):
  A. frame-index decodability from each grid cell's per-frame feature:
       * raw                          → may include global scene drift
       * per-cell temporally centered (minus that cell's mean over time)
                                       → location-SPECIFIC temporal change
  B. grid temporal cos(grid[t,c], grid[t+Δ,c]) for Δ∈{1,5,10,20}, same cell,
     vs a cross (random different cell/time) floor.

Verdict
-------
  PATCH_GRID_HAS_TEMPORAL → centered frame-index R² > 0.1 OR grid cos decays
    clearly with Δ (and the decay is markedly larger than the object-pooled
    appearance's ~0.046). Motion is in the raw patches, lost at object pooling →
    build a temporal-leaning patch channel (more frames, fewer cells, zero-init
    gate, LoRA on).
  PATCH_GRID_TEMPORALLY_FLAT → even the raw grid is flat → Temporal is not
    recoverable from these features/sampling; a patch channel will not help.

Pure inference; vision_features come from the frozen SigLIP, so any checkpoint
works. Compare directly against outputs/probe_appearance_temporal.json.

Usage:
    python scripts/probe_patch_grid_temporal.py \
        --stage3_checkpoint outputs/stage3_.../checkpoints/best.ckpt \
        --video_dir all_test --num_videos 12 --grid_size 4 \
        --output outputs/probe_patch_grid_temporal.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from data.video_chatgpt_dataset import compute_scene_cut_mask, load_video
from scripts.visualize_stage3_inventory import load_vqa_model

DELTAS = (1, 5, 10, 20)  # match probe_appearance_temporal for direct comparison


def _ridge_r2(X_tr, Y_tr, X_te, Y_te, lam=1e-2):
    X_tr = np.asarray(X_tr, np.float64); Y_tr = np.asarray(Y_tr, np.float64)
    X_te = np.asarray(X_te, np.float64); Y_te = np.asarray(Y_te, np.float64)
    if Y_tr.ndim == 1:
        Y_tr = Y_tr[:, None]; Y_te = Y_te[:, None]
    xm, ym = X_tr.mean(0), Y_tr.mean(0)
    xs = X_tr.std(0) + 1e-8
    Xc, Yc = (X_tr - xm) / xs, Y_tr - ym
    n, d = Xc.shape
    W = np.linalg.solve(Xc.T @ Xc + lam * n * np.eye(d), Xc.T @ Yc)
    pred = ((X_te - xm) / xs) @ W + ym
    ss_res = ((Y_te - pred) ** 2).sum()
    ss_tot = ((Y_te - Y_te.mean(0)) ** 2).sum()
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


@torch.no_grad()
def grid_one(model, video_path, num_frames, image_size, grid_size, device):
    """Return the raw SigLIP patch grid sequence (T, C=grid², D), NO object/
    attention pooling — just spatial adaptive-avg-pool of each frame's patches."""
    frames_raw = load_video(str(video_path), num_frames=num_frames, image_size=image_size)
    cut_np, _ = compute_scene_cut_mask(
        frames_raw, enabled=True, method="hsv_bhattacharyya",
        threshold=0.35, h_bins=50, s_bins=60)
    scene_cut = torch.from_numpy(cut_np).bool().unsqueeze(0).to(device)
    frames = torch.from_numpy(frames_raw).float().permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    frames = ((frames - mean) / std).unsqueeze(0).to(device)

    enc = model.encode_video(frames, scene_cut_mask=scene_cut)
    vfeat = enc["vision_features"][0].float()            # (T, N, D)
    T, N, D = vfeat.shape
    side = int(round(math.sqrt(N)))
    assert side * side == N, f"N={N} not a perfect square"
    x = vfeat.reshape(T, side, side, D).permute(0, 3, 1, 2)        # (T, D, side, side)
    x = F.adaptive_avg_pool2d(x, (grid_size, grid_size))           # (T, D, G, G)
    grid = x.flatten(2).transpose(1, 2).contiguous()              # (T, C, D)
    return grid.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--stage3_checkpoint", required=True)
    ap.add_argument("--selection_file", default="outputs/viz_by_type/selection.json")
    ap.add_argument("--video_dir", default=None)
    ap.add_argument("--num_videos", type=int, default=12)
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--grid_size", type=int, default=4,
                    help="G: each frame's 27x27 patches pooled to GxG cells "
                         "(4 matches the old patch-bypass; try 1 for whole-frame).")
    ap.add_argument("--ridge_lambda", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--output", default="outputs/probe_patch_grid_temporal.json")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_vqa_model(args.config, args.stage3_checkpoint, device)
    model.eval()

    paths = []
    if args.selection_file and Path(args.selection_file).exists():
        sel = json.load(open(args.selection_file))
        items = sel.values() if isinstance(sel, dict) else sel
        for it in items:
            vp = it.get("video_path") if isinstance(it, dict) else None
            if vp:
                paths.append(Path(vp))
    if args.video_dir:
        vids = sorted(Path(args.video_dir).glob("*.mp4"))
        random.Random(args.seed).shuffle(vids)
        paths += vids[: args.num_videos]
    seen, uniq = set(), []
    for p in paths:
        if str(p) not in seen:
            seen.add(str(p)); uniq.append(p)
    if len(uniq) < 2:
        print("Need >= 2 videos."); sys.exit(1)
    print(f"Probing {len(uniq)} videos, raw patch grid {args.grid_size}x{args.grid_size}...")

    per_video = []
    decay_num = {d: 0.0 for d in DELTAS}; decay_den = {d: 0 for d in DELTAS}
    floor_sum = 0.0; floor_n = 0
    rng = random.Random(args.seed)

    for vp in uniq:
        try:
            grid = grid_one(model, vp, args.num_frames, args.image_size,
                            args.grid_size, device)             # (T, C, D)
        except Exception as e:  # noqa: BLE001
            print(f"  skip {vp.name}: {e}"); continue
        T, C, D = grid.shape
        cell_mean = grid.mean(dim=0, keepdim=True)              # (1, C, D) per-cell temporal mean
        centered = grid - cell_mean
        grid_n = F.normalize(grid, dim=-1)

        rows = {"raw": [], "cen": [], "t": []}
        for t in range(T):
            for c in range(C):
                rows["raw"].append(grid[t, c].numpy())
                rows["cen"].append(centered[t, c].numpy())
                rows["t"].append(t / max(T - 1, 1))
        per_video.append(rows)

        for c in range(C):
            for t in range(T):
                for d in DELTAS:
                    if t + d < T:
                        decay_num[d] += float((grid_n[t, c] * grid_n[t + d, c]).sum())
                        decay_den[d] += 1
        # cross floor: random different (t,c) pairs (different cell or far apart)
        all_pos = [(t, c) for t in range(T) for c in range(C)]
        for _ in range(min(len(all_pos), 1000)):
            (t1, c1) = rng.choice(all_pos); (t2, c2) = rng.choice(all_pos)
            if c1 != c2:
                floor_sum += float((grid_n[t1, c1] * grid_n[t2, c2]).sum())
                floor_n += 1
        print(f"  {vp.name}: T={T} C={C}")

    def by_video_r2(key):
        r = random.Random(args.seed)
        idx = list(range(len(per_video))); r.shuffle(idx)
        n_te = max(1, len(idx) // 3); te, tr = set(idx[:n_te]), set(idx[n_te:])
        def st(which, k):
            a = [np.asarray(per_video[i][k]) for i in which if len(per_video[i][k])]
            return np.concatenate(a, 0) if a else np.zeros((0, 1))
        Xtr, Xte = st(tr, key), st(te, key)
        Ytr, Yte = st(tr, "t"), st(te, "t")
        if Xtr.shape[0] < 10 or Xte.shape[0] < 5:
            return float("nan")
        return _ridge_r2(Xtr, Ytr.ravel(), Xte, Yte.ravel(), args.ridge_lambda)

    r2_raw = by_video_r2("raw")
    r2_cen = by_video_r2("cen")
    decay = {f"cos_delta_{d}": (decay_num[d] / decay_den[d] if decay_den[d] else float("nan"))
             for d in DELTAS}
    floor = floor_sum / floor_n if floor_n else float("nan")

    cos1 = decay[f"cos_delta_{DELTAS[0]}"]; cosL = decay[f"cos_delta_{DELTAS[-1]}"]
    drop = cos1 - cosL if not (np.isnan(cos1) or np.isnan(cosL)) else float("nan")
    # APPEARANCE (object-pooled) reference drop was ~0.046; require the raw grid to
    # be clearly more dynamic than that, and a positive object-specific R².
    has_temporal = (not np.isnan(r2_cen) and r2_cen > 0.1) or \
                   (not np.isnan(drop) and drop > 0.10 and not np.isnan(floor) and cosL > floor + 0.03)
    verdict = ("PATCH_GRID_HAS_TEMPORAL — the raw patch grid carries decodable "
               "temporal structure (more dynamic than the object-pooled appearance). "
               "Motion is lost at object pooling; a temporal-leaning patch channel "
               "(more frames, fewer cells, zero-init gate, LoRA on) is worth "
               "building.") if has_temporal else (
               "PATCH_GRID_TEMPORALLY_FLAT — even the raw patch grid is temporally "
               "flat; Temporal is not recoverable from these features/sampling. A "
               "patch channel will not help. The limit is sampling/content, not the "
               "object pooling.")

    result = {
        "n_videos": len(per_video),
        "grid_size": args.grid_size,
        "r2_frame_index_raw": r2_raw,
        "r2_frame_index_cell_centered": r2_cen,     # decision metric
        "grid_temporal_cos_decay": decay,
        "cos_decay_drop_d1_to_dlast": drop,
        "cross_cell_cos_floor": floor,
        "reference_object_pooled_appearance_drop": 0.046,  # from probe_appearance_temporal
        "verdict": verdict,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.output, "w"), indent=2)

    print(f"\n=== RAW PATCH GRID {args.grid_size}x{args.grid_size} TEMPORAL STRUCTURE ===")
    print(f"  R² frame-index ← grid (raw)           : {r2_raw:.4f}")
    print(f"  R² frame-index ← grid (cell-centered) : {r2_cen:.4f}   ***decision***")
    print("  cos(grid[t], grid[t+Δ]) same cell:")
    for d in DELTAS:
        print(f"    Δ={d:>2}: {decay[f'cos_delta_{d}']:.4f}")
    print(f"  cross-cell floor                      : {floor:.4f}")
    print(f"  decay drop (Δ1→Δ{DELTAS[-1]})              : {drop:.4f}   "
          f"(object-pooled appearance ref ≈ 0.046)")
    print(f"\nVERDICT: {verdict}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
