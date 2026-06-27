#!/usr/bin/env python3
"""
Probe: does the per-frame pooled SigLIP APPEARANCE sequence carry usable
temporal structure — i.e., can Stage 3 solve Temporal at all?

Why
---
The first temporal probe (probe_temporal_signal.py) tested the 64-d Stage-2
trajectory state and the centroid-velocity, and found them weak — but that test
is confounded (fragmented attention makes Δcentroid noisy; 100-frame sampling
over minute-long clips makes adjacent-frame velocity erratic). It also never
tested the RICHEST temporally-varying signal we actually have: the per-frame
attention-pooled SigLIP appearance of each object (appearance_seq, 1152-d). An
object's appearance trajectory (stand→sit, pick-up→put-down) IS the temporal /
action signal, and SigLIP is a strong encoder. Stage 3 currently destroys it by
mean-pooling 8 uniform segments.

This probe decides, de-confounded, whether finer appearance-over-time tokens at
Stage 3 are worth building:

  A. Frame-index decodability — linear-decode the normalized frame index t/T from
     the per-frame feature, on CLEAN (high-objectness) slots:
       * appearance (raw)            → R² may include scene drift
       * appearance (per-object centered: minus that object's mean appearance)
                                      → object-SPECIFIC temporal evolution
       * states_seq (64-d traj)      → baseline (expected weak)
       * observations_seq (25-d)     → baseline
  B. Appearance temporal evolution — mean cos(appear[t], appear[t+Δ]) for
     Δ∈{1,5,10,20} on clean same-instance tracks. Decaying with Δ ⇒ the object's
     appearance evolves (temporal structure); flat-and-high ⇒ static (no signal).
     Cross-object cos is reported as the floor.

Verdict
-------
  APPEARANCE_HAS_TEMPORAL → centered frame-index R²(clean) > 0.1 OR appearance
    cos clearly decays with Δ. Finer/order-preserving appearance-time tokens at
    Stage 3 will help Temporal. Build them.
  APPEARANCE_TEMPORALLY_FLAT → even the appearance sequence is temporally flat;
    Stage-3 token reshaping cannot create temporal content (upstream problem:
    Stage-1 slot temporal-invariance + sampling). Do not build Stage-3 temporal
    tokens on this signal.

objectness = mass×(1−entropy) (the Stage-3 frag-filter signal), clean = above the
per-video median. Pure-inference, no training.

Usage:
    python scripts/probe_appearance_temporal.py \
        --stage3_checkpoint outputs/stage3_.../checkpoints/best.ckpt \
        --video_dir all_test --num_videos 12 \
        --output outputs/probe_appearance_temporal.json
"""

from __future__ import annotations

import argparse
import json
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

VIS_THR = 0.5
# observation indices used by the real Stage-3 frag filter (TypedObjectTokenProjector).
OBS_MASS_IDX = 2
OBS_ENTROPY_IDX = 7
DELTAS = (1, 5, 10, 20)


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
def encode_one(model, video_path, num_frames, image_size, device):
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
    attn = enc["attention_normalized"][0].float()       # (T,K,N) sum_n=1
    vfeat = enc["vision_features"][0].float()            # (T,N,1152)
    appearance = torch.einsum("tkn,tnd->tkd", attn, vfeat)  # (T,K,1152)
    states = enc["states_seq"][0].float().cpu()          # (T,K,64)
    obs = enc["observations_seq"][0].float().cpu()       # (T,K,25)
    p_vis = enc["p_visible_seq"][0].float().cpu()        # (T,K)
    iid = enc["object_index_map"][0].long().cpu()        # (T,K)
    return appearance.cpu(), states, obs, p_vis, iid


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
    ap.add_argument("--output", default="outputs/probe_appearance_temporal.json")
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
    print(f"Probing {len(uniq)} videos for appearance temporal structure...")

    per_video = []           # frame-index regression samples (clean slots)
    decay_num = {d: 0.0 for d in DELTAS}; decay_den = {d: 0 for d in DELTAS}
    cross_cos_sum = 0.0; cross_cos_n = 0

    for vp in uniq:
        try:
            appr, states, obs, p_vis, iid = encode_one(
                model, vp, args.num_frames, args.image_size, device)
        except Exception as e:  # noqa: BLE001
            print(f"  skip {vp.name}: {e}"); continue
        T, K, _ = appr.shape
        objness = obs[..., OBS_MASS_IDX] * (1.0 - obs[..., OBS_ENTROPY_IDX].clamp(0, 1))
        valid = (p_vis > VIS_THR) & (iid >= 0)
        if valid.sum() < 10:
            continue
        thr = float(objness[valid].median())             # per-video clean cut
        clean = valid & (objness >= thr)

        # per-object mean appearance (over clean frames of that object) for centering
        appr_n = F.normalize(appr, dim=-1)
        obj_mean = {}
        for k in range(K):
            for t in range(T):
                if clean[t, k]:
                    u = int(iid[t, k])
                    obj_mean.setdefault(u, []).append(appr[t, k])
        obj_mean = {u: torch.stack(v, 0).mean(0) for u, v in obj_mean.items() if len(v)}

        rows = {"appr": [], "appr_cen": [], "states": [], "obs": [], "t": []}
        for t in range(T):
            for k in range(K):
                if not clean[t, k]:
                    continue
                u = int(iid[t, k])
                rows["appr"].append(appr[t, k].numpy())
                rows["appr_cen"].append((appr[t, k] - obj_mean[u]).numpy())
                rows["states"].append(states[t, k].numpy())
                rows["obs"].append(obs[t, k].numpy())
                rows["t"].append(t / max(T - 1, 1))
        if rows["t"]:
            per_video.append(rows)

        # B. temporal cos decay on clean same-instance tracks
        for k in range(K):
            for t in range(T):
                if not clean[t, k]:
                    continue
                for d in DELTAS:
                    if t + d < T and clean[t + d, k] and iid[t + d, k] == iid[t, k]:
                        decay_num[d] += float((appr_n[t, k] * appr_n[t + d, k]).sum())
                        decay_den[d] += 1
        # cross-object floor: random clean pairs, different instance, same frame-ish
        cl_pos = [(t, k) for t in range(T) for k in range(K) if clean[t, k]]
        rng = random.Random(args.seed)
        for _ in range(min(len(cl_pos), 500)):
            (t1, k1) = rng.choice(cl_pos); (t2, k2) = rng.choice(cl_pos)
            if iid[t1, k1] != iid[t2, k2]:
                cross_cos_sum += float((appr_n[t1, k1] * appr_n[t2, k2]).sum())
                cross_cos_n += 1
        print(f"  {vp.name}: {len(rows['t'])} clean samples")

    def by_video_r2(key):
        rng = random.Random(args.seed)
        idx = list(range(len(per_video))); rng.shuffle(idx)
        n_te = max(1, len(idx) // 3); te, tr = set(idx[:n_te]), set(idx[n_te:])
        def stack(which):
            a = [np.asarray(per_video[i][key]) for i in which if len(per_video[i][key])]
            return np.concatenate(a, 0) if a else np.zeros((0, 1))
        def stackt(which):
            a = [np.asarray(per_video[i]["t"]) for i in which if len(per_video[i]["t"])]
            return np.concatenate(a, 0) if a else np.zeros((0,))
        Xtr, Xte = stack(tr), stack(te); Ytr, Yte = stackt(tr), stackt(te)
        if Xtr.shape[0] < 10 or Xte.shape[0] < 5:
            return float("nan")
        return _ridge_r2(Xtr, Ytr, Xte, Yte, args.ridge_lambda)

    r2_appr = by_video_r2("appr")
    r2_appr_cen = by_video_r2("appr_cen")
    r2_states = by_video_r2("states")
    r2_obs = by_video_r2("obs")
    decay = {f"cos_delta_{d}": (decay_num[d] / decay_den[d] if decay_den[d] else float("nan"))
             for d in DELTAS}
    cross_floor = cross_cos_sum / cross_cos_n if cross_cos_n else float("nan")

    cos1 = decay.get(f"cos_delta_{DELTAS[0]}", float("nan"))
    cosL = decay.get(f"cos_delta_{DELTAS[-1]}", float("nan"))
    decays = (not np.isnan(cos1) and not np.isnan(cosL) and (cos1 - cosL) > 0.05
              and not np.isnan(cross_floor) and cosL > cross_floor + 0.03)
    has_temporal = (not np.isnan(r2_appr_cen) and r2_appr_cen > 0.1) or decays
    verdict = ("APPEARANCE_HAS_TEMPORAL — the per-object appearance sequence carries "
               "decodable temporal structure. Finer / order-preserving appearance-"
               "time tokens at Stage 3 should help Temporal. Build them.") if has_temporal else (
               "APPEARANCE_TEMPORALLY_FLAT — even the appearance sequence is "
               "temporally flat per object; Stage-3 token reshaping cannot create "
               "temporal content. The limit is upstream (Stage-1 slot temporal-"
               "invariance / sampling), not the token interface.")

    result = {
        "n_videos": len(per_video),
        "clean_samples": int(sum(len(v["t"]) for v in per_video)),
        "r2_frame_index": {
            "from_appearance": r2_appr,
            "from_appearance_object_centered": r2_appr_cen,   # decision metric
            "from_states_64d": r2_states,
            "from_observations_25d": r2_obs,
        },
        "appearance_temporal_cos_decay": decay,
        "cross_object_cos_floor": cross_floor,
        "verdict": verdict,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.output, "w"), indent=2)

    print("\n=== FRAME-INDEX DECODABILITY (clean slots, by-video split) ===")
    print(f"  R² ← appearance (raw)             : {r2_appr:.4f}")
    print(f"  R² ← appearance (object-centered) : {r2_appr_cen:.4f}   ***decision***")
    print(f"  R² ← states_seq (64-d traj)       : {r2_states:.4f}")
    print(f"  R² ← observations (25-d)          : {r2_obs:.4f}")
    print("=== APPEARANCE TEMPORAL cos(appear[t], appear[t+Δ]) (clean tracks) ===")
    for d in DELTAS:
        print(f"  Δ={d:>2}: {decay[f'cos_delta_{d}']:.4f}")
    print(f"  cross-object floor                : {cross_floor:.4f}")
    print(f"\nVERDICT: {verdict}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
