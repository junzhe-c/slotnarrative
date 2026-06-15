#!/usr/bin/env python3
"""
Probe: WHERE does the temporal signal die — static content, sparse sampling, or
the SigLIP encoder discarding motion? This is the missing "motion source" probe;
it decides which temporal-token solution (if any) can work.

Prior probes established: object-pooled appearance is temporally flat; the raw
SigLIP patch grid is only modestly dynamic (~31% range traversal, saturating);
the trajectory state / centroid velocity are weak. All of those are SigLIP-
derived. The open question: is that because (A) the videos are basically static
at this sampling, (B) real motion exists but is ALIASED by 100-frame sampling,
or (C) motion exists and is sampled, but the SigLIP IMAGE encoder doesn't encode
it (per-frame appearance barely moves). Each implies a different fix:
  A → temporal is unsolvable from these clips (content limit). No token helps.
  B → denser frame sampling (cheap-ish) recovers motion → sample more frames.
  C → SigLIP is the binding constraint → need a motion-aware source (optical
      flow channel, or a video backbone), NOT just token reshaping.

Method (per video, model-light): compare three quantities between consecutive
SAMPLED frames, at the standard sampling and (optionally) a DENSE sampling:
  * pixel_motion   = mean |frame[t+1]-frame[t]| / 255            (raw pixel change)
  * flow_mag       = mean optical-flow magnitude (cv2 Farneback, if available)
  * feat_change    = 1 - cos(globalSigLIP[t], globalSigLIP[t+1]) (encoder change)
Disambiguation:
  pixel/flow LOW (sparse & dense)            → (A) static content.
  pixel/flow(dense) >> pixel/flow(sparse)    → (B) motion aliased by sampling.
  pixel/flow HIGH but feat_change LOW        → (C) SigLIP discards motion.

Pure-ish inference (SigLIP global features via encode_video). cv2 optional.

Usage:
    python scripts/probe_motion_vs_features.py \
        --stage3_checkpoint outputs/stage3_.../checkpoints/best.ckpt \
        --video_dir all_test --num_videos 12 \
        --dense_num_frames 300 \
        --output outputs/probe_motion_vs_features.json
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

try:
    import cv2
    _HAS_CV2 = True
except Exception:  # noqa: BLE001
    _HAS_CV2 = False


def pixel_motion(frames_u8):
    """frames_u8: (T,H,W,3) uint8. Mean abs consecutive-frame pixel change /255."""
    f = frames_u8.astype(np.float32) / 255.0
    d = np.abs(f[1:] - f[:-1])               # (T-1,H,W,3)
    return d.reshape(d.shape[0], -1).mean(axis=1)   # (T-1,) per-transition


def flow_mag(frames_u8):
    """Mean optical-flow magnitude per transition (cv2 Farneback), normalized by
    image diagonal so it's scale-free. Returns None if cv2 unavailable."""
    if not _HAS_CV2:
        return None
    T, H, W, _ = frames_u8.shape
    diag = (H ** 2 + W ** 2) ** 0.5
    gray = [cv2.cvtColor(frames_u8[t], cv2.COLOR_RGB2GRAY) for t in range(T)]
    mags = []
    for t in range(T - 1):
        fl = cv2.calcOpticalFlowFarneback(
            gray[t], gray[t + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        m = np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2).mean() / diag
        mags.append(float(m))
    return np.asarray(mags)


@torch.no_grad()
def siglip_feat_change(model, frames_u8, image_size, device):
    """1 - cos(globalSigLIP[t], globalSigLIP[t+1]) over sampled frames."""
    frames = torch.from_numpy(frames_u8).float().permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    frames = ((frames - mean) / std).unsqueeze(0).to(device)
    T = frames.shape[1]
    cut = torch.zeros(1, max(T - 1, 1), dtype=torch.bool, device=device)
    enc = model.encode_video(frames, scene_cut_mask=cut)
    vfeat = enc["vision_features"][0].float()            # (T,N,D)
    g = F.normalize(vfeat.mean(dim=1), dim=-1)           # (T,D) global per frame
    cos = (g[:-1] * g[1:]).sum(dim=-1)                   # (T-1,)
    return (1.0 - cos).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--stage3_checkpoint", required=True)
    ap.add_argument("--selection_file", default="outputs/viz_by_type/selection.json")
    ap.add_argument("--video_dir", default=None)
    ap.add_argument("--num_videos", type=int, default=12)
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--dense_num_frames", type=int, default=300,
                    help="second, denser sampling to test motion aliasing; "
                         "0 disables the dense pass.")
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--output", default="outputs/probe_motion_vs_features.json")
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
    if len(uniq) < 1:
        print("Need >= 1 video."); sys.exit(1)
    print(f"Probing motion vs features on {len(uniq)} videos "
          f"(cv2 flow: {'on' if _HAS_CV2 else 'OFF — pixel-diff only'})...")

    pm_sparse, pm_dense, fl_sparse, fc = [], [], [], []
    for vp in uniq:
        try:
            fr = load_video(str(vp), num_frames=args.num_frames, image_size=args.image_size)
            pm_sparse.append(pixel_motion(fr).mean())
            fc.append(siglip_feat_change(model, fr, args.image_size, device).mean())
            fm = flow_mag(fr)
            if fm is not None:
                fl_sparse.append(fm.mean())
            if args.dense_num_frames and args.dense_num_frames > args.num_frames:
                frd = load_video(str(vp), num_frames=args.dense_num_frames,
                                 image_size=args.image_size)
                pm_dense.append(pixel_motion(frd).mean())
        except Exception as e:  # noqa: BLE001
            print(f"  skip {vp.name}: {e}"); continue
        print(f"  {vp.name}: pixΔ={pm_sparse[-1]:.4f} "
              f"siglipΔ={fc[-1]:.4f}"
              + (f" flow={fl_sparse[-1]:.5f}" if fl_sparse else "")
              + (f" pixΔ_dense={pm_dense[-1]:.4f}" if pm_dense else ""))

    def m(x):
        return float(np.mean(x)) if len(x) else float("nan")
    pm_s, pm_d, fl_s, fcm = m(pm_sparse), m(pm_dense), m(fl_sparse), m(fc)
    # ratio of SigLIP feature change to pixel motion: low ⇒ encoder compresses motion
    feat_per_pixel = (fcm / pm_s) if (pm_s and not np.isnan(pm_s) and pm_s > 1e-6) else float("nan")
    dense_gain = (pm_d / pm_s) if (not np.isnan(pm_d) and pm_s > 1e-6) else float("nan")

    # Heuristic disambiguation (report numbers; thresholds are guidance).
    static = (not np.isnan(pm_s) and pm_s < 0.02) and (np.isnan(pm_d) or pm_d < 0.025)
    aliased = (not np.isnan(dense_gain) and dense_gain > 1.5)
    encoder_limit = (not np.isnan(pm_s) and pm_s > 0.03) and \
                    (not np.isnan(feat_per_pixel) and feat_per_pixel < 0.5)
    if static:
        verdict = ("STATIC_CONTENT — little pixel motion even densely sampled. "
                   "Temporal is not solvable from these clips; no temporal token "
                   "helps. (Sanity-check the videos / clip selection.)")
    elif encoder_limit and not aliased:
        verdict = ("ENCODER_LIMIT — real pixel motion exists but SigLIP features "
                   "barely change (feat/pixel ratio low). The frozen image encoder "
                   "discards motion → a motion-aware SOURCE is required: optical-"
                   "flow temporal channel (cheaper) or a video backbone (heavier). "
                   "Token reshaping alone will not solve Temporal.")
    elif aliased:
        verdict = ("SAMPLING_ALIASED — dense sampling shows markedly more motion "
                   "than 100-frame sampling. Denser frame sampling will recover "
                   "fast motion; combine with a non-pooling per-frame channel.")
    else:
        verdict = ("MIXED — inspect the numbers: feat/pixel ratio (encoder), "
                   "dense_gain (sampling), pixel/flow magnitude (content). "
                   "Likely a combination; flow channel is the safest single fix.")

    result = {
        "n_videos": len(pm_sparse),
        "cv2_flow_available": _HAS_CV2,
        "pixel_motion_sparse": pm_s,
        "pixel_motion_dense": pm_d,
        "dense_over_sparse_ratio": dense_gain,
        "optical_flow_mag_sparse": fl_s,
        "siglip_global_feat_change": fcm,
        "siglip_change_per_pixel_motion": feat_per_pixel,  # low ⇒ encoder discards motion
        "verdict": verdict,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.output, "w"), indent=2)

    print("\n=== MOTION SOURCE vs SigLIP FEATURES ===")
    print(f"  pixel motion (sparse {args.num_frames}f)   : {pm_s:.4f}")
    if not np.isnan(pm_d):
        print(f"  pixel motion (dense {args.dense_num_frames}f)   : {pm_d:.4f}   "
              f"(dense/sparse = {dense_gain:.2f})")
    if not np.isnan(fl_s):
        print(f"  optical-flow magnitude (sparse)   : {fl_s:.5f}")
    print(f"  SigLIP global feat change (1-cos) : {fcm:.4f}")
    print(f"  feat-change / pixel-motion        : {feat_per_pixel:.3f}   "
          f"(low ⇒ encoder discards motion)")
    print(f"\nVERDICT: {verdict}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
