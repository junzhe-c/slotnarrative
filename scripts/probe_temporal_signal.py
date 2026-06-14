#!/usr/bin/env python3
"""
Probe: is the temporal / motion signal PRESENT in the per-frame upstream
features that Stage 3 receives — or has it been washed out before Stage 3?

Why
---
First-principles stage analysis concluded the Temporal/Spatial weakness is a
Stage-3 TOKEN-INTERFACE problem (8-segment mean pooling destroys intra-segment
order; geometry drowned by appearance), NOT a missing-signal problem. This probe
decides that empirically and cheaply (offline, no training), so we know whether
fixing Stage 3 is sufficient or whether Stage 2 (causal→bidirectional conv,
appearance-into-trajectory, multi-scale deltas) must also be retrained.

What it tests (per-frame, BEFORE Stage-3 pooling), on a frozen checkpoint:
  1. Motion decodability — can a linear map predict instantaneous velocity
     (Δcentroid between t and t+1) from the per-frame feature at t?
       * X = states_seq  (64-d Stage-2 trajectory state)   → R²_states
       * X = observations_seq (25-d, has centroid+flow)     → R²_obs
  2. Temporal-position decodability — can the per-frame state predict the
     normalized frame index t/T (i.e. does it encode "when")?   → R²_time

Decision
--------
  * R²_obs (and/or R²_states) clearly > 0  → instantaneous motion IS present
    per-frame in what Stage 3 receives. Stage 3 pools it away → fixing the
    Stage-3 token interface (finer temporal tokens / order-preserving pool) is
    SUFFICIENT. Do NOT retrain Stage 2.
  * R²_obs ≈ 0 too → motion signal is genuinely weak upstream → Stage 2 retrain
    (bidirectional conv / appearance-into-traj / multi-scale deltas) is needed.

centroid is observations[...,0:2] (AttentionStatistics: cx,cy first), velocity is
its forward difference over visible, same-instance, non-cut transitions.

Usage:
    python scripts/probe_temporal_signal.py \
        --stage3_checkpoint outputs/stage3_.../checkpoints/best.ckpt \
        --video_dir all_test --num_videos 12 \
        --output outputs/probe_temporal.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from data.video_chatgpt_dataset import compute_scene_cut_mask, load_video
from scripts.visualize_stage3_inventory import load_vqa_model

VIS_THR = 0.5
CENTROID_IDX = (0, 1)  # observations[...,0:2] = (cx, cy)


def _ridge_r2(X_tr, Y_tr, X_te, Y_te, lam=1e-2):
    """Closed-form ridge with train-standardized features/targets; variance-
    weighted R² on the test split (same estimator as probe_slot_content)."""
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
def encode_one(model, video_path, num_frames, image_size, device):
    frames_raw = load_video(str(video_path), num_frames=num_frames, image_size=image_size)
    cut_np, _ = compute_scene_cut_mask(
        frames_raw, enabled=True, method="hsv_bhattacharyya",
        threshold=0.35, h_bins=50, s_bins=60)
    scene_cut = torch.from_numpy(cut_np).bool().unsqueeze(0).to(device)  # (1,T-1)

    frames = torch.from_numpy(frames_raw).float().permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    frames = ((frames - mean) / std).unsqueeze(0).to(device)

    enc = model.encode_video(frames, scene_cut_mask=scene_cut)
    states = enc["states_seq"][0].float().cpu()          # (T, K, 64)
    obs = enc["observations_seq"][0].float().cpu()       # (T, K, 25)
    p_vis = enc["p_visible_seq"][0].float().cpu()        # (T, K)
    iid = enc["object_index_map"][0].long().cpu()        # (T, K), -1 = none
    cut = scene_cut[0].cpu()                             # (T-1,)
    return states, obs, p_vis, iid, cut


def collect_samples(states, obs, p_vis, iid, cut):
    """Per-frame features at t with the forward velocity target (centroid
    difference t→t+1), over visible, same-instance, non-cut transitions."""
    T, K, _ = states.shape
    cx = obs[..., CENTROID_IDX[0]]
    cy = obs[..., CENTROID_IDX[1]]
    Xs, Xo, Yvel, Ytime = [], [], [], []
    for t in range(T - 1):
        if bool(cut[t]):
            continue
        for k in range(K):
            if p_vis[t, k] <= VIS_THR or p_vis[t + 1, k] <= VIS_THR:
                continue
            if iid[t, k] < 0 or iid[t, k] != iid[t + 1, k]:
                continue
            vx = float(cx[t + 1, k] - cx[t, k])
            vy = float(cy[t + 1, k] - cy[t, k])
            Xs.append(states[t, k].numpy())
            Xo.append(obs[t, k].numpy())
            Yvel.append([vx, vy])
            Ytime.append(t / max(T - 1, 1))
    return Xs, Xo, Yvel, Ytime


def by_video_r2(per_video, key_x, key_y, lam, seed):
    rng = random.Random(seed)
    idx = list(range(len(per_video)))
    rng.shuffle(idx)
    n_te = max(1, len(idx) // 3)
    te, tr = set(idx[:n_te]), set(idx[n_te:])

    def stack(which, key):
        arrs = [np.asarray(per_video[i][key]) for i in which if len(per_video[i][key])]
        return np.concatenate(arrs, 0) if arrs else np.zeros((0, 1))

    Xtr, Xte = stack(tr, key_x), stack(te, key_x)
    Ytr, Yte = stack(tr, key_y), stack(te, key_y)
    if Xtr.shape[0] < 10 or Xte.shape[0] < 5:
        return float("nan")
    return _ridge_r2(Xtr, Ytr, Xte, Yte, lam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--stage3_checkpoint", required=True)
    ap.add_argument("--selection_file", default="outputs/viz_by_type/selection.json")
    ap.add_argument("--video_dir", default=None)
    ap.add_argument("--num_videos", type=int, default=12)
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--ridge_lambda", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--output", default="outputs/probe_temporal.json")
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
    print(f"Probing {len(uniq)} videos for temporal/motion signal...")

    per_video = []
    for vp in uniq:
        try:
            states, obs, p_vis, iid, cut = encode_one(
                model, vp, args.num_frames, args.image_size, device)
        except Exception as e:  # noqa: BLE001
            print(f"  skip {vp.name}: {e}"); continue
        Xs, Xo, Yvel, Ytime = collect_samples(states, obs, p_vis, iid, cut)
        per_video.append({"states": Xs, "obs": Xo, "vel": Yvel, "time": Ytime,
                          "n": len(Xs)})
        print(f"  {vp.name}: {len(Xs)} valid transitions")

    r2_vel_states = by_video_r2(per_video, "states", "vel", args.ridge_lambda, args.seed)
    r2_vel_obs = by_video_r2(per_video, "obs", "vel", args.ridge_lambda, args.seed)
    r2_time_states = by_video_r2(per_video, "states", "time", args.ridge_lambda, args.seed)

    motion_present = (not np.isnan(r2_vel_obs) and r2_vel_obs > 0.1) or \
                     (not np.isnan(r2_vel_states) and r2_vel_states > 0.1)
    verdict = ("STAGE3_SUFFICIENT — instantaneous motion IS present per-frame in "
               "the features Stage 3 receives; it is pooled away. Fix the Stage-3 "
               "token interface (finer/order-preserving temporal tokens). Do NOT "
               "retrain Stage 2.") if motion_present else (
               "STAGE2_NEEDED — motion is weak even per-frame upstream; Stage-3 "
               "token changes cannot recover it. Retrain Stage 2 (bidirectional "
               "conv / appearance-into-traj / multi-scale deltas).")

    result = {
        "n_videos": len(per_video),
        "total_transitions": int(sum(v["n"] for v in per_video)),
        "r2_velocity_from_states": r2_vel_states,
        "r2_velocity_from_observations": r2_vel_obs,
        "r2_frame_index_from_states": r2_time_states,
        "verdict": verdict,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.output, "w"), indent=2)

    print("\n=== TEMPORAL / MOTION SIGNAL PROBE ===")
    print(f"  R² velocity  ← states_seq (64-d traj) : {r2_vel_states:.4f}")
    print(f"  R² velocity  ← observations (25-d)    : {r2_vel_obs:.4f}")
    print(f"  R² frame-idx ← states_seq             : {r2_time_states:.4f}")
    print(f"\nVERDICT: {verdict}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
