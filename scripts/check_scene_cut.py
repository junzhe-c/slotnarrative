"""
Sanity check: is scene_cut detection actually firing on real data?

Loads N video chunks via the same VideoChatGPTDataset pipeline used in
training (same scene_cut config from yaml), and reports:
  - per-chunk scene_cut_rate distribution (mean / median / p90 / max)
  - fraction of chunks with at least one cut
  - score distribution
  - how many chunks were retried under prefer_same_shot_chunks

Usage:
    python scripts/check_scene_cut.py --config configs/stage1_routeC.yaml --num_chunks 200
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import yaml

from data.video_chatgpt_dataset import VideoChatGPTDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1_routeC.yaml")
    parser.add_argument("--num_chunks", type=int, default=200,
                        help="Number of chunks to sample from the dataset.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    scene_cfg = data_cfg.get("scene_cut", {})

    print("=" * 70)
    print(f"Config: {args.config}")
    print(f"  scene_cut.enable                  = {scene_cfg.get('enable', False)}")
    print(f"  scene_cut.method                  = {scene_cfg.get('method', 'hsv_bhattacharyya')}")
    print(f"  scene_cut.threshold               = {scene_cfg.get('threshold', 0.35)}")
    print(f"  scene_cut.prefer_same_shot_chunks = {scene_cfg.get('prefer_same_shot_chunks', False)}")
    print(f"  scene_cut.max_retries             = {scene_cfg.get('max_retries', 3)}")
    print(f"  chunk_size                        = {data_cfg.get('chunk_size')}")
    print(f"  num_frames                        = {data_cfg.get('num_frames')}")
    print(f"  image_size                        = {data_cfg.get('image_size')}")
    print("=" * 70)

    dataset = VideoChatGPTDataset(
        video_dir=data_cfg["video_dir"],
        num_frames=data_cfg.get("num_frames", 100),
        image_size=data_cfg.get("image_size", 384),
        chunk_size=data_cfg.get("chunk_size", None),
        normalize_type='siglip',
        horizontal_flip=False,
        scene_cut_enabled=scene_cfg.get("enable", False),
        scene_cut_method=scene_cfg.get("method", "hsv_bhattacharyya"),
        scene_cut_threshold=scene_cfg.get("threshold", 0.35),
        scene_cut_h_bins=scene_cfg.get("h_bins", 50),
        scene_cut_s_bins=scene_cfg.get("s_bins", 60),
        scene_cut_prefer_same_shot_chunks=scene_cfg.get("prefer_same_shot_chunks", False),
        scene_cut_max_retries=scene_cfg.get("max_retries", 3),
    )

    print(f"Dataset size: {len(dataset)}")
    print(f"Sampling {args.num_chunks} chunks...")
    print()

    rng = np.random.default_rng(args.seed)
    indices = rng.choice(len(dataset), size=min(args.num_chunks, len(dataset)), replace=False)

    rates = []
    n_cuts_per_chunk = []
    n_chunks_with_any_cut = 0
    all_scores = []
    n_pairs = 0
    n_cut_pairs = 0
    chunk_size_observed = None

    for k, i in enumerate(indices):
        try:
            sample = dataset[int(i)]
        except Exception as e:
            print(f"  [skip] idx={i}: {e}")
            continue
        mask = sample.get("scene_cut_mask", None)
        scores = sample.get("scene_cut_score", None)
        if mask is None:
            print(f"  [warn] idx={i}: no scene_cut_mask in sample")
            continue
        mask = mask.numpy().astype(bool)
        scores = scores.numpy().astype(np.float32) if scores is not None else None

        if chunk_size_observed is None:
            chunk_size_observed = int(mask.size + 1)
        rate = float(mask.mean()) if mask.size > 0 else 0.0
        rates.append(rate)
        cut_count = int(mask.sum())
        n_cuts_per_chunk.append(cut_count)
        if cut_count > 0:
            n_chunks_with_any_cut += 1
        if scores is not None:
            all_scores.append(scores)
        n_pairs += mask.size
        n_cut_pairs += cut_count

        if (k + 1) % 50 == 0:
            print(f"  processed {k + 1}/{len(indices)} chunks...")

    rates = np.array(rates, dtype=np.float32)
    n_cuts_per_chunk = np.array(n_cuts_per_chunk, dtype=np.int32)
    all_scores = np.concatenate(all_scores) if all_scores else np.array([])
    n_valid = len(rates)

    print()
    print("=" * 70)
    print(f"Results over {n_valid} valid chunks (chunk_size observed = {chunk_size_observed})")
    print("=" * 70)
    print(f"Total (t,t+1) pairs scanned : {n_pairs}")
    print(f"  flagged as cut            : {n_cut_pairs}  ({100*n_cut_pairs/max(n_pairs,1):.2f}%)")
    print()
    print(f"Per-chunk scene_cut_rate (proportion of cut pairs within a chunk):")
    print(f"  mean   = {rates.mean():.4f}")
    print(f"  median = {np.median(rates):.4f}")
    print(f"  p10/p25/p75/p90 = "
          f"{np.percentile(rates,10):.4f} / "
          f"{np.percentile(rates,25):.4f} / "
          f"{np.percentile(rates,75):.4f} / "
          f"{np.percentile(rates,90):.4f}")
    print(f"  max    = {rates.max():.4f}")
    print()
    print(f"Chunks containing at least one cut : {n_chunks_with_any_cut}/{n_valid}  "
          f"({100*n_chunks_with_any_cut/max(n_valid,1):.1f}%)")
    print(f"Chunks with 0 cuts (clean)         : {n_valid - n_chunks_with_any_cut}/{n_valid}  "
          f"({100*(n_valid - n_chunks_with_any_cut)/max(n_valid,1):.1f}%)")
    print()
    cnt = Counter(int(c) for c in n_cuts_per_chunk)
    for k in sorted(cnt.keys()):
        bar = "#" * min(50, cnt[k])
        print(f"  chunks with {k} cuts: {cnt[k]:4d}  {bar}")

    if all_scores.size > 0:
        thr = scene_cfg.get("threshold", 0.35)
        print()
        print(f"Score distribution (threshold = {thr}):")
        for q in [5, 25, 50, 75, 90, 95, 99]:
            print(f"  p{q:02d} = {np.percentile(all_scores, q):.4f}")
        print(f"  fraction of pairs above threshold = "
              f"{(all_scores > thr).mean():.4f}")

    print("=" * 70)
    if rates.max() < 1e-6:
        print("[!] WARNING: scene_cut_mask is ALWAYS empty. scene_cut is not detecting anything.")
    elif rates.mean() < 0.005:
        print("[!] Note: very low cut rate. scene_cut is firing but rarely.")
    else:
        print("[OK] scene_cut is firing on real data.")


if __name__ == "__main__":
    main()
