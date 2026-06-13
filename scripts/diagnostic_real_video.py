"""
Diagnostic script: Analyze observation signal quality on real video.

Run on a few real videos WITHOUT full training to verify:
1. Flow magnitude is significantly larger than MOVi-C (~0.08)
2. Morphology stats have reasonable variance
3. Presence pseudo-labels produce sensible visible/invisible splits
4. SA attention quality on real video (entropy distribution)

Usage:
    python scripts/diagnostic_real_video.py \
        --checkpoint ./outputs/stage2_step4/checkpoints/best-ari.ckpt \
        --video_dir ./dataset/activitynet_videos \
        --num_videos 20 --num_frames 24
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--num_videos", type=int, default=20)
    parser.add_argument("--num_frames", type=int, default=24)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load model
    from utils.config import load_config
    from models.slot_video_encoder import build_slot_video_encoder
    from models.narrative.observation_extractor import ObjectObservationExtractor
    from models.narrative.presence_estimator import AttentionStatistics

    logging.info("Loading checkpoint...")
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)

    # Extract model config from checkpoint hparams if available
    hparams = ckpt.get('hyper_parameters', {})
    model_cfg = hparams.get('model', {})
    if not model_cfg:
        logging.warning("No model config in checkpoint, using defaults")
        model_cfg = {
            'vision_encoder': {'name': 'siglip', 'checkpoint': 'google/siglip-so400m-patch14-384', 'freeze': True},
            'feature_adapter': {'enable': True, 'num_layers': 2},
            'slot_attention': {'num_slots': 11, 'slot_dim': 64, 'num_iterations': 3,
                               'num_iterations_first': 3, 'num_iterations_other': 2, 'hidden_dim': 256},
            'learned_init': {'enable': True},
            'predictor': {'num_layers': 1, 'num_heads': 4},
            'decoder': {'enable': True, 'type': 'mlp', 'hidden_dims': [1024, 1024, 1024]},
        }

    model = build_slot_video_encoder(model_cfg)
    # Load only model weights (prefix model.)
    model_state = {k.replace('model.', ''): v for k, v in state_dict.items() if k.startswith('model.')}
    if model_state:
        model.load_state_dict(model_state, strict=False)
    model.to(device).eval()

    spatial_size = model.spatial_size
    obs_extractor = ObjectObservationExtractor(
        spatial_size=spatial_size, enable_motion=True, enable_morphology=True
    ).to(device)

    # Load videos
    from data.video_chatgpt_dataset import VideoChatGPTDataset
    dataset = VideoChatGPTDataset(
        video_dir=args.video_dir,
        num_frames=args.num_frames,
        image_size=args.image_size,
        normalize_type='siglip',
    )

    num_videos = min(args.num_videos, len(dataset))
    logging.info(f"Analyzing {num_videos} videos from {args.video_dir}")

    # Collect statistics
    all_flow_mag = []
    all_entropy = []
    all_mass = []
    all_peak = []
    all_x_skew_std = []
    all_x_kurt_std = []
    all_conf = []
    N = spatial_size ** 2

    with torch.no_grad():
        for i in range(num_videos):
            sample = dataset[i]
            frames = sample['video'].unsqueeze(0).to(device)  # (1, T, C, H, W)

            outputs = model(frames, return_features=True, return_reconstruction=False)
            # Use patch-normalized attention for observation/statistics.
            # 'attention' (slot-competitive, sum_k=1) is for argmax/segmentation.
            attention = outputs.get('attention_normalized', outputs['attention']).detach()
            vision_features = outputs['vision_features'].detach()

            obs = obs_extractor(attention, vision_features)  # (1, T, K, 26)

            # Extract components
            # Observation layout: [0:12] spatial, [12:17] flow(5d), [17:25] morphology(8d)
            # Spatial: cx=0, cy=1, mass=2, σ_xx=3, σ_yy=4, σ_xy=5, max_attn=6, entropy=7, border×4=8-11
            # Flow: mean_flow_x=12, mean_flow_y=13, flow_var=14, flow_mag=15, energy=16
            # Morphology: x_skew=17, x_kurt=18, y_skew=19, y_kurt=20, aspect=21, x_peak=22, y_peak=23, ent_ratio=24
            entropy = obs[0, :, :, 7]      # (T, K)
            mass = obs[0, :, :, 2]         # (T, K)
            peak = obs[0, :, :, 6]         # (T, K)
            flow_mag = obs[0, 1:, :, 15]   # (T-1, K), skip t=0
            x_skew = obs[0, :, :, 17]      # (T, K) — was incorrectly 18
            x_kurt = obs[0, :, :, 18]      # (T, K) — was incorrectly 19

            all_entropy.append(entropy.cpu())
            all_mass.append(mass.cpu())
            all_peak.append(peak.cpu())
            if flow_mag.numel() > 0:
                all_flow_mag.append(flow_mag.cpu())
            all_x_skew_std.append(x_skew.std(dim=0).cpu())  # std over time per slot
            all_x_kurt_std.append(x_kurt.std(dim=0).cpu())

            # Confidence for pseudo-labels
            conf = (1 - entropy) * (peak * N)  # (T, K)
            all_conf.append(conf.cpu())

            if (i + 1) % 5 == 0:
                logging.info(f"  Processed {i+1}/{num_videos}")

    # Aggregate
    all_entropy = torch.cat(all_entropy, dim=0)
    all_mass = torch.cat(all_mass, dim=0)
    all_peak = torch.cat(all_peak, dim=0)
    all_flow_mag = torch.cat(all_flow_mag, dim=0) if all_flow_mag else torch.zeros(1)
    all_conf = torch.cat(all_conf, dim=0)

    # Report
    print("\n" + "=" * 70)
    print("REAL VIDEO DIAGNOSTIC REPORT")
    print("=" * 70)

    print(f"\n--- Flow magnitude (compare: MOVi-C ≈ 0.08) ---")
    print(f"  mean: {all_flow_mag.mean():.4f}")
    print(f"  std:  {all_flow_mag.std():.4f}")
    print(f"  max:  {all_flow_mag.max():.4f}")
    print(f"  Ratio vs MOVi-C: {all_flow_mag.mean() / 0.08:.1f}x")

    print(f"\n--- Attention entropy ---")
    print(f"  mean: {all_entropy.mean():.4f}")
    print(f"  std:  {all_entropy.std():.4f}")
    print(f"  % slots with entropy < 0.5: {(all_entropy < 0.5).float().mean()*100:.1f}%")
    print(f"  % slots with entropy > 0.9: {(all_entropy > 0.9).float().mean()*100:.1f}%")

    print(f"\n--- Peak (max_attn) ---")
    print(f"  mean: {all_peak.mean():.6f}")
    print(f"  std:  {all_peak.std():.6f}")

    print(f"\n--- Pseudo-label confidence: (1-ent) × (peak×N) ---")
    print(f"  mean: {all_conf.mean():.4f}")
    print(f"  std:  {all_conf.std():.4f}")
    for tau in [0.5, 1.0, 2.0, 3.0]:
        ratio = (all_conf > tau).float().mean() * 100
        print(f"  τ={tau:.1f}: {ratio:.1f}% slots classified as visible")

    print(f"\n--- Morphology stability (x_skew temporal std) ---")
    all_skew_std = torch.cat(all_x_skew_std, dim=0)
    all_kurt_std = torch.cat(all_x_kurt_std, dim=0)
    print(f"  x_skew temporal std: mean={all_skew_std.mean():.4f} (lower = more stable)")
    print(f"  x_kurt temporal std: mean={all_kurt_std.mean():.4f} (lower = more stable)")

    print(f"\n--- Recommendations ---")
    if all_flow_mag.mean() > 0.2:
        print(f"  Flow signal is STRONG ({all_flow_mag.mean():.3f} >> 0.08). Good for temporal learning.")
    elif all_flow_mag.mean() > 0.1:
        print(f"  Flow signal is MODERATE. Should work but watch for plateau.")
    else:
        print(f"  Flow signal is WEAK. Consider using RAFT precomputed flow.")

    vis_ratio_1 = (all_conf > 1.0).float().mean() * 100
    if 20 < vis_ratio_1 < 80:
        print(f"  Pseudo-label visible ratio at τ=1.0 is {vis_ratio_1:.0f}%. Good split.")
    elif vis_ratio_1 > 80:
        print(f"  Pseudo-label visible ratio at τ=1.0 is {vis_ratio_1:.0f}%. τ may need increasing.")
    else:
        print(f"  Pseudo-label visible ratio at τ=1.0 is {vis_ratio_1:.0f}%. τ may need decreasing.")

    if all_kurt_std.mean() > 2.0:
        print(f"  Kurtosis is very noisy (std={all_kurt_std.mean():.2f}). Consider dropping it.")
    else:
        print(f"  Kurtosis stability is acceptable.")

    print("=" * 70)


if __name__ == "__main__":
    main()