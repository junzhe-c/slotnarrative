#!/usr/bin/env python
"""
Slot Attention 可视化分析工具。

功能：
  1. Attention Map 可视化（best/worst by ARI）
  2. Slot Mass 分布
  3. Per-sample FG-ARI 直方图 + 双 ckpt scatter
  4. Per-frame FG-ARI Curve（T=24 时序退化分析，最重要）
  5. Long-range Cosine Decay Curve（Δ=1~20 的 slot 一致性衰减）
  6. 双 ckpt 对比：自动找出"ckpt1 差 → ckpt2 好"的样本

Usage:
    # 单 ckpt（Phase-0，T=4 训练，在 T=24 val 上评估）
    python scripts/visualize_slots.py \
        --ckpt outputs/.../best-phase0.ckpt \
        --data_config configs/data/movi_c.yaml \
        --label1 Phase0 --output_dir vis/phase0

    # 双 ckpt 对比
    python scripts/visualize_slots.py \
        --ckpt outputs/.../best-phase0.ckpt \
        --ckpt2 outputs/.../best-phase1_T24.ckpt \
        --data_config configs/data/movi_c.yaml \
        --label1 Phase0 --label2 Phase1_T24 \
        --output_dir vis/compare
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple

from data import datamodules
from utils.config import Config
from utils.metrics import VideoARI, VideoIoU

# ─────────────────────────────────────────────────────────────
# 20-color palette
# ─────────────────────────────────────────────────────────────
COLORS = np.array([
    [228,26,28],[55,126,184],[77,175,74],[152,78,163],
    [255,127,0],[255,255,51],[166,86,40],[247,129,191],
    [153,153,153],[0,204,204],[204,0,204],[102,255,102],
    [255,102,102],[102,102,255],[204,204,0],[0,128,128],
    [128,0,128],[128,128,0],[0,0,128],[128,0,0],
], dtype=np.float32) / 255.0


# =============================================================
# Model loading
# =============================================================
def load_model(ckpt_path: str, model_config: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = None
    if "hyper_parameters" in ckpt:
        hp = ckpt["hyper_parameters"]
        cfg = hp.get("cfg", hp if "model" in hp else None)
    if cfg is None:
        cfg = ckpt.get("config")
    if cfg is None:
        with open(model_config, "r") as f:
            cfg = yaml.safe_load(f)

    model_type = cfg.get("model", {}).get("type", "canonical_deformation")
    if model_type == "unified" or "unified" in str(ckpt_path).lower():
        from models.unified_slot_encoder import build_unified_slot_encoder
        model = build_unified_slot_encoder(cfg)
    else:
        from models.canonical_deformation_encoder import build_canonical_deformation_encoder
        model = build_canonical_deformation_encoder(cfg)

    sd = ckpt.get("state_dict", ckpt.get("model", {}))
    new_sd = {k.removeprefix("model.").removeprefix("module."): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    if missing:
        print(f"  [load] missing keys: {len(missing)}")
    if unexpected:
        print(f"  [load] unexpected keys: {len(unexpected)}")
    model.to(device).eval()
    return model, cfg


def _forward(model, frames):
    import inspect
    sig = inspect.signature(model.forward)
    if "phase" in sig.parameters:
        return model(frames, phase=0)
    elif "enable_deformation" in sig.parameters:
        return model(frames, enable_deformation=False)
    return model(frames)


# =============================================================
# Helpers
# =============================================================
def _attn_to_masks(attn, hw):
    B, T, K, N = attn.shape
    H, W = hw
    p = int(N ** 0.5)
    a = attn.reshape(B*T, K, p, p)
    a = F.interpolate(a, (H, W), mode="bilinear", align_corners=False)
    idx = a.argmax(1)
    m = F.one_hot(idx, K).permute(0,3,1,2).float()
    return m.reshape(B, T, K, H, W)


def _process_gt(gt_raw, target_shape, device):
    B, T, _, H, W = target_shape
    try:
        gt = gt_raw.to(device)
        if gt.dim() == 4:
            gh, gw = gt.shape[-2:]
            if gh != H or gw != W:
                gt = F.interpolate(gt.float().unsqueeze(1), (T, H, W), mode="nearest").squeeze(1).long()
            nc = int(gt.max().item()) + 1
            gt = F.one_hot(gt.long(), nc).permute(0,1,4,2,3).float()
        elif gt.dim() == 5:
            gt = gt.float()
            gh, gw = gt.shape[-2:]
            if gh != H or gw != W:
                Bg, Tg, Kg = gt.shape[:3]
                gt = F.interpolate(gt.reshape(Bg*Tg, Kg, gh, gw), (H, W), mode="nearest")
                gt = gt.reshape(Bg, Tg, Kg, H, W)
        else:
            return None
        return gt
    except Exception:
        return None


def _per_frame_ari(gt_masks_t, pred_masks_t):
    """单帧 FG-ARI。gt/pred: (1,1,C,H,W)."""
    try:
        m = VideoARI(ignore_background=True, ignore_overlaps=True)
        m.update(gt_masks_t, pred_masks_t)
        v = m.compute().item()
        return v if not np.isnan(v) else None
    except Exception:
        return None


def denorm(frame):
    img = frame.permute(1,2,0).cpu().numpy() * 0.5 + 0.5
    return np.clip(img, 0., 1.)


# =============================================================
# Evaluation
# =============================================================
@torch.no_grad()
def run_evaluation(model, dataloader, device, max_samples=None):
    results = []
    count = 0
    total = len(dataloader)
    if max_samples is not None:
        total = min(total, max_samples)

    for batch in tqdm(dataloader, total=total, desc="Evaluating"):
        if max_samples is not None and count >= max_samples:
            break
        frames = batch["video"]
        if frames.dim() == 5 and frames.shape[1] == 3 and frames.shape[2] > 3:
            frames = frames.permute(0,2,1,3,4)
        frames = frames.float().to(device)
        B, T, C, H, W = frames.shape

        outputs = _forward(model, frames)
        attn = outputs.get("attention_aligned", outputs.get("attention"))
        slots = outputs.get("slots_aligned", outputs.get("slots"))

        seg_key = "segmentations" if "segmentations" in batch else "segmentation"
        gt_raw = batch.get(seg_key)

        for b in range(B):
            if max_samples is not None and count >= max_samples:
                break

            N = attn.shape[-1]
            sample = {
                "idx": count,
                "frames": frames[b].cpu(),
                "attn": attn[b].cpu(),
                "slots": slots[b].cpu(),
                "mass": attn[b].sum(-1).cpu() / N,  # 归一化到 [0,1]
            }

            # ---- per-sample & per-frame FG-ARI ----
            if gt_raw is not None:
                attn_b = attn[b:b+1]
                pred = _attn_to_masks(attn_b, (H, W))
                gt_b = _process_gt(gt_raw[b:b+1], pred.shape, device)
                if gt_b is not None:
                    # whole-video ARI
                    try:
                        m = VideoARI(ignore_background=True, ignore_overlaps=True)
                        m.update(gt_b.cpu(), pred.cpu())
                        v = m.compute().item()
                        if not np.isnan(v):
                            sample["fg_ari"] = v
                    except Exception:
                        pass

                    # per-frame ARI curve
                    pf_aris = []
                    for t in range(T):
                        gt_t = gt_b[:, t:t+1]      # (1,1,C_gt,H,W)
                        pred_t = pred[:, t:t+1]     # (1,1,K,H,W)
                        a = _per_frame_ari(gt_t.cpu(), pred_t.cpu())
                        pf_aris.append(a)
                    sample["per_frame_ari"] = pf_aris  # list of T floats or None

            results.append(sample)
            count += 1

    return results


# =============================================================
# Plot 1+2: Segmentation Masks
# =============================================================
def plot_masks(sample, path, title=""):
    frames = sample["frames"]
    attn = sample["attn"]
    T, K, N = attn.shape
    H, W = frames.shape[-2:]
    p = int(N**0.5)
    ari_str = f"  ARI={sample['fg_ari']:.3f}" if "fg_ari" in sample else ""

    fig, axes = plt.subplots(T, 3, figsize=(15, 4*T))
    if T == 1: axes = axes[np.newaxis, :]
    fig.suptitle(f"{title}#{sample['idx']}{ari_str}", fontsize=13, y=1.0)

    for t in range(T):
        img = denorm(frames[t])
        a = attn[t].reshape(K, p, p)
        a_up = F.interpolate(a.unsqueeze(0), (H,W), mode="bilinear", align_corners=False)[0]
        assign = a_up.argmax(0).numpy()
        colored = np.zeros((H,W,3))
        for k in range(K):
            colored[assign==k] = COLORS[k%len(COLORS)]
        overlay = img*0.4 + colored*0.6

        axes[t,0].imshow(img);     axes[t,0].axis("off")
        axes[t,1].imshow(colored); axes[t,1].axis("off")
        axes[t,2].imshow(overlay); axes[t,2].axis("off")
        if t == 0:
            axes[t,0].set_title("Original")
            axes[t,1].set_title("Slot Masks")
            axes[t,2].set_title("Overlay")

    patches = [mpatches.Patch(color=COLORS[k%len(COLORS)], label=f"s{k}") for k in range(min(K,15))]
    fig.legend(handles=patches, loc="center right", fontsize=7, ncol=1, bbox_to_anchor=(1.06,0.5))
    plt.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)


# =============================================================
# Plot 3: Slot Mass
# =============================================================
def plot_mass(samples, path, title=""):
    masses = torch.stack([s["mass"].mean(0) for s in samples])
    K = masses.shape[1]
    mean_mass = masses.mean(0)
    order = mean_mass.argsort(descending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"{title}Slot Mass", fontsize=13)

    ax1.bar(range(K), mean_mass[order].numpy(),
            color=[COLORS[i%len(COLORS)] for i in range(K)])
    ax1.axhline(0.05/K, color="red", ls="--", alpha=.5, label="empty thr")
    ax1.set_xlabel("Slot (sorted)"); ax1.set_ylabel("Mean Mass (ratio)"); ax1.legend()

    active = (masses > 1.0/K * 0.05).sum(1).numpy()
    ax2.hist(active, bins=range(K+2), edgecolor="black", alpha=.7)
    ax2.axvline(active.mean(), color="red", ls="--", label=f"mean={active.mean():.1f}")
    ax2.set_xlabel("# Active Slots"); ax2.set_ylabel("# Samples"); ax2.legend()

    plt.tight_layout(); fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)


# =============================================================
# Plot 4: Per-sample ARI histogram + scatter comparison
# =============================================================
def plot_ari(s1, path, title="", s2=None, lb1="ckpt1", lb2="ckpt2"):
    has2 = s2 is not None
    fig, axes = plt.subplots(1, 2 if has2 else 1, figsize=(13 if has2 else 7, 5))
    if not isinstance(axes, np.ndarray): axes = [axes]
    fig.suptitle(f"{title}Per-sample FG-ARI", fontsize=13)

    v1 = [s["fg_ari"] for s in s1 if "fg_ari" in s]
    if not v1: plt.close(fig); return
    axes[0].hist(v1, bins=25, alpha=.7, edgecolor="black", label=lb1)
    axes[0].axvline(np.mean(v1), color="r", ls="--", label=f"mean={np.mean(v1):.3f}")
    if has2:
        v2 = [s["fg_ari"] for s in s2 if "fg_ari" in s]
        axes[0].hist(v2, bins=25, alpha=.5, edgecolor="black", label=lb2)
        axes[0].axvline(np.mean(v2), color="blue", ls="--", label=f"mean={np.mean(v2):.3f}")
    axes[0].set_xlabel("FG-ARI"); axes[0].set_ylabel("Count"); axes[0].legend()

    if has2:
        map2 = {s["idx"]: s.get("fg_ari") for s in s2}
        paired = [(s["fg_ari"], map2[s["idx"]]) for s in s1
                  if "fg_ari" in s and map2.get(s["idx"]) is not None]
        if paired:
            a1, a2 = np.array([p[0] for p in paired]), np.array([p[1] for p in paired])
            delta = a2 - a1
            sc = axes[1].scatter(a1, a2, c=delta, cmap="RdYlGn",
                                 edgecolors="black", linewidths=.4, s=40)
            axes[1].plot([0,1],[0,1], "k--", alpha=.3)
            axes[1].set_xlabel(f"{lb1} FG-ARI"); axes[1].set_ylabel(f"{lb2} FG-ARI")
            axes[1].set_title("Green=improved")
            plt.colorbar(sc, ax=axes[1], label="Δ ARI")
            n_up, n_dn = int((delta>0).sum()), int((delta<0).sum())
            axes[1].text(.05,.95, f"Improved {n_up}\nDegraded {n_dn}",
                         transform=axes[1].transAxes, va="top", fontsize=10,
                         bbox=dict(boxstyle="round", fc="white", alpha=.8))
    plt.tight_layout(); fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)


# =============================================================
# Plot 5: Per-frame FG-ARI Curve (★ 最重要的时序指标)
# =============================================================
def plot_per_frame_ari(
    s1: List[Dict],
    path: str,
    title: str = "",
    s2: Optional[List[Dict]] = None,
    lb1: str = "ckpt1",
    lb2: str = "ckpt2",
):
    """
    对每帧单独算 FG-ARI，画 mean±std 曲线。
    一张图同时看：首帧分割质量(起点)、时序稳定性(是否下降)、退化拐点。
    """
    def _gather(samples):
        curves = []
        for s in samples:
            pf = s.get("per_frame_ari")
            if pf is None:
                continue
            vals = [v if v is not None else np.nan for v in pf]
            curves.append(vals)
        if not curves:
            return None, None, None
        arr = np.array(curves)  # (N_samples, T)
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        T = arr.shape[1]
        return mean, std, T

    mean1, std1, T1 = _gather(s1)
    if mean1 is None:
        print("  No per-frame ARI data for ckpt1, skipping.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(f"{title}Per-frame FG-ARI Curve", fontsize=13)

    x1 = np.arange(T1)
    ax.plot(x1, mean1, "o-", color="C0", label=f"{lb1} (mean={np.nanmean(mean1):.3f})", markersize=3)
    ax.fill_between(x1, mean1 - std1, mean1 + std1, alpha=.15, color="C0")

    if s2 is not None:
        mean2, std2, T2 = _gather(s2)
        if mean2 is not None:
            x2 = np.arange(T2)
            ax.plot(x2, mean2, "s-", color="C1", label=f"{lb2} (mean={np.nanmean(mean2):.3f})", markersize=3)
            ax.fill_between(x2, mean2 - std2, mean2 + std2, alpha=.15, color="C1")

    ax.set_xlabel("Frame Index")
    ax.set_ylabel("FG-ARI")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=.3)

    plt.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# =============================================================
# Plot 6: Long-range Cosine Decay Curve (★ 第二重要的时序指标)
# =============================================================
def plot_cos_decay(
    s1: List[Dict],
    path: str,
    title: str = "",
    s2: Optional[List[Dict]] = None,
    lb1: str = "ckpt1",
    lb2: str = "ckpt2",
):
    """
    cos(slot_k^t, slot_k^{t+Δ}) 随 Δ 增大的衰减曲线。
    衰减慢 = slot 在长距离上仍能追踪同一物体。
    """
    def _compute(samples):
        all_slots = [s["slots"] for s in samples]  # list of (T, K, D)
        if not all_slots:
            return None

        T = all_slots[0].shape[0]
        max_delta = T - 1
        cos_per_delta = []

        for delta in range(1, max_delta + 1):
            vals = []
            for sl in all_slots:
                sl_norm = F.normalize(sl, dim=-1)  # (T, K, D)
                # cos(t, t+delta) for all valid t
                sims = (sl_norm[:-delta] * sl_norm[delta:]).sum(-1)  # (T-delta, K)
                vals.append(sims.mean().item())
            cos_per_delta.append((delta, np.mean(vals), np.std(vals)))

        return cos_per_delta  # list of (delta, mean_cos, std_cos)

    data1 = _compute(s1)
    if data1 is None:
        print("  No slot data for cos decay, skipping.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(f"{title}Long-range Cosine Decay", fontsize=13)

    ds1, ms1, ss1 = zip(*data1)
    ds1, ms1, ss1 = np.array(ds1), np.array(ms1), np.array(ss1)
    ax.plot(ds1, ms1, "o-", color="C0", label=lb1, markersize=3)
    ax.fill_between(ds1, ms1-ss1, ms1+ss1, alpha=.15, color="C0")

    if s2 is not None:
        data2 = _compute(s2)
        if data2 is not None:
            ds2, ms2, ss2 = zip(*data2)
            ds2, ms2, ss2 = np.array(ds2), np.array(ms2), np.array(ss2)
            ax.plot(ds2, ms2, "s-", color="C1", label=lb2, markersize=3)
            ax.fill_between(ds2, ms2-ss2, ms2+ss2, alpha=.15, color="C1")

    ax.set_xlabel("Frame Gap (Δ)")
    ax.set_ylabel("Mean Cosine Similarity")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=.3)

    plt.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# =============================================================
# Plot 7: Comparison grid (most improved / degraded)
# =============================================================
def compare_and_visualize(s1, s2, out_dir, lb1, lb2, top_k=5):
    map1 = {s["idx"]: s for s in s1 if "fg_ari" in s}
    map2 = {s["idx"]: s for s in s2 if "fg_ari" in s}
    common = sorted(set(map1) & set(map2))
    if not common:
        print("  No common samples with ARI for comparison.")
        return

    rows = [(i, map2[i]["fg_ari"]-map1[i]["fg_ari"],
             map1[i]["fg_ari"], map2[i]["fg_ari"]) for i in common]
    rows.sort(key=lambda x: -x[1])

    d = out_dir / "comparison"
    d.mkdir(parents=True, exist_ok=True)

    print(f"\n  Top-{top_k} most IMPROVED:")
    for rank, (idx, delta, a1, a2) in enumerate(rows[:top_k]):
        print(f"    #{idx}  {lb1}={a1:.3f} → {lb2}={a2:.3f}  Δ={delta:+.3f}")
        plot_masks(map1[idx], str(d/f"improved_{rank}_{lb1}_s{idx}.png"), f"[{lb1}] ")
        plot_masks(map2[idx], str(d/f"improved_{rank}_{lb2}_s{idx}.png"), f"[{lb2}] ")

    print(f"\n  Top-{top_k} most DEGRADED:")
    for rank, (idx, delta, a1, a2) in enumerate(rows[-top_k:]):
        print(f"    #{idx}  {lb1}={a1:.3f} → {lb2}={a2:.3f}  Δ={delta:+.3f}")
        plot_masks(map1[idx], str(d/f"degraded_{rank}_{lb1}_s{idx}.png"), f"[{lb1}] ")
        plot_masks(map2[idx], str(d/f"degraded_{rank}_{lb2}_s{idx}.png"), f"[{lb2}] ")

    summary = {
        "n_samples": len(common),
        "n_improved": int(sum(1 for r in rows if r[1]>0)),
        "n_degraded": int(sum(1 for r in rows if r[1]<0)),
        "mean_delta": float(np.mean([r[1] for r in rows])),
        "top_improved": [{"idx":int(r[0]),"d":float(r[1]),"a1":float(r[2]),"a2":float(r[3])} for r in rows[:top_k]],
        "top_degraded": [{"idx":int(r[0]),"d":float(r[1]),"a1":float(r[2]),"a2":float(r[3])} for r in rows[-top_k:]],
    }
    (d/"summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n  Summary: {summary['n_improved']} improved, "
          f"{summary['n_degraded']} degraded, mean Δ={summary['mean_delta']:+.3f}")


# =============================================================
# Main
# =============================================================
def parse_args():
    p = argparse.ArgumentParser(description="Slot Attention Visualization")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ckpt2", default=None)
    p.add_argument("--config", default="configs/canonical_deformation.yaml")
    p.add_argument("--data_config", default="configs/data/movi_c.yaml")
    p.add_argument("--data_dir", default="./dataset")
    p.add_argument("--output_dir", default="outputs/vis")
    p.add_argument("--max_samples", type=int, default=None,
                   help="Max samples (default: all)")
    p.add_argument("--num_vis", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--label1", default="ckpt1")
    p.add_argument("--label2", default="ckpt2")
    return p.parse_args()


def _run_one(ckpt_path, args, dl, device, label):
    print(f"\n{'='*60}\n  {label}: {ckpt_path}\n{'='*60}")
    model, _ = load_model(ckpt_path, args.config, device)
    samples = run_evaluation(model, dl, device, args.max_samples)
    del model; torch.cuda.empty_cache()

    aris = [s["fg_ari"] for s in samples if "fg_ari" in s]
    if aris:
        print(f"  FG-ARI: mean={np.mean(aris):.4f}  min={np.min(aris):.4f}  "
              f"max={np.max(aris):.4f}  ({len(aris)} samples)")
    return samples


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    # data
    with open(args.data_config) as f:
        dcfg = yaml.safe_load(f)
    dm = datamodules.build(Config(dcfg), data_dir=args.data_dir)
    dm.setup("validate"); dl = dm.val_dataloader()

    # ---- ckpt 1 ----
    s1 = _run_one(args.ckpt, args, dl, device, args.label1)
    d1 = out / args.label1; d1.mkdir(parents=True, exist_ok=True)

    with_ari = sorted([s for s in s1 if "fg_ari" in s], key=lambda s: s["fg_ari"])

    print(f"\nPlotting → {d1}")
    for i, s in enumerate(with_ari[:args.num_vis]):
        plot_masks(s, str(d1/f"worst_{i:02d}_s{s['idx']}.png"), f"[{args.label1} WORST] ")
    for i, s in enumerate(reversed(with_ari[-args.num_vis:])):
        plot_masks(s, str(d1/f"best_{i:02d}_s{s['idx']}.png"), f"[{args.label1} BEST] ")

    plot_mass(s1, str(d1/"slot_mass.png"), f"[{args.label1}] ")
    plot_ari(s1, str(d1/"ari_dist.png"), f"[{args.label1}] ", lb1=args.label1)
    plot_per_frame_ari(s1, str(d1/"per_frame_ari.png"), f"[{args.label1}] ", lb1=args.label1)
    plot_cos_decay(s1, str(d1/"cos_decay.png"), f"[{args.label1}] ", lb1=args.label1)

    # ---- ckpt 2 (optional) ----
    s2 = None
    if args.ckpt2:
        s2 = _run_one(args.ckpt2, args, dl, device, args.label2)
        d2 = out / args.label2; d2.mkdir(parents=True, exist_ok=True)

        with_ari2 = sorted([s for s in s2 if "fg_ari" in s], key=lambda s: s["fg_ari"])
        for i, s in enumerate(with_ari2[:args.num_vis]):
            plot_masks(s, str(d2/f"worst_{i:02d}_s{s['idx']}.png"), f"[{args.label2} WORST] ")
        for i, s in enumerate(reversed(with_ari2[-args.num_vis:])):
            plot_masks(s, str(d2/f"best_{i:02d}_s{s['idx']}.png"), f"[{args.label2} BEST] ")

        plot_mass(s2, str(d2/"slot_mass.png"), f"[{args.label2}] ")

        # ---- comparison plots ----
        plot_ari(s1, str(out/"ari_comparison.png"), "",
                 s2=s2, lb1=args.label1, lb2=args.label2)

        plot_per_frame_ari(s1, str(out/"per_frame_ari_comparison.png"), "",
                           s2=s2, lb1=args.label1, lb2=args.label2)

        plot_cos_decay(s1, str(out/"cos_decay_comparison.png"), "",
                       s2=s2, lb1=args.label1, lb2=args.label2)

        compare_and_visualize(s1, s2, out, args.label1, args.label2, top_k=args.num_vis)

    print(f"\n✅  Done → {out}")


if __name__ == "__main__":
    main()