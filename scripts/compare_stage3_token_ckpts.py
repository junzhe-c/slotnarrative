#!/usr/bin/env python3
"""
Batch-compare projected ID tokens and state tokens between two Stage3 checkpoints.

Upstream encode (SA / memory / inventory) is frozen, so pre-projection inputs are
identical; only projector MLP weights differ between ckpts.

Outputs:
  - per-video JSON with id/state token cosine + norm deltas
  - summary JSON aggregated over videos
  - bar chart comparing mean id vs state token cosine per video

Usage:
    python scripts/compare_stage3_token_ckpts.py \\
        --config configs/stage3_vqa.yaml \\
        --checkpoint_a /root/autodl-tmp/outputs/stage3_vqa_withoutlora/checkpoints/epoch01.ckpt \\
        --checkpoint_b /root/autodl-tmp/outputs/stage3_vqa_withoutlora/checkpoints/epoch00.ckpt \\
        --selection_file outputs/viz_by_type/selection.json \\
        --output_dir outputs/token_ckpt_compare_epoch01_vs_epoch00
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("DECORD_EOF_RETRY_MAX", "20480")
os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))
_SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(_SCRIPTS))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data.video_chatgpt_dataset import load_video
from utils.config import load_config
from visualize_stage3_temporal_tokens import _encode_and_project, _prepare_frames
from visualize_stage3_inventory import (
    load_vqa_model,
    scene_cut_cfg_from_config,
    scene_cut_mask_from_frames,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

TYPE_NAMES = {
    0: "Motion", 1: "Spatial", 2: "Temporal", 3: "YesNo", 4: "Color",
    5: "Object", 6: "Location", 7: "Number", 8: "Other",
}


def _token_cosine_stats(
    tok_a: np.ndarray,
    mask_a: np.ndarray,
    tok_b: np.ndarray,
    mask_b: np.ndarray,
) -> dict:
    """Cosine + L2 norm delta for aligned token tensors with matching masks."""
    valid = (mask_a > 0.5) & (mask_b > 0.5)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {
            "n_valid": 0,
            "mean_cos": None,
            "min_cos": None,
            "mean_norm_a": None,
            "mean_norm_b": None,
            "mean_norm_delta": None,
            "mean_norm_ratio": None,
        }

    va = torch.from_numpy(tok_a[valid])
    vb = torch.from_numpy(tok_b[valid])
    cos = F.cosine_similarity(va, vb, dim=-1).numpy()
    norm_a = torch.linalg.norm(va, dim=-1).numpy()
    norm_b = torch.linalg.norm(vb, dim=-1).numpy()

    return {
        "n_valid": n_valid,
        "mean_cos": float(cos.mean()),
        "min_cos": float(cos.min()),
        "max_cos": float(cos.max()),
        "std_cos": float(cos.std()),
        "mean_norm_a": float(norm_a.mean()),
        "mean_norm_b": float(norm_b.mean()),
        "mean_norm_delta": float((norm_b - norm_a).mean()),
        "mean_norm_ratio": float((norm_b / norm_a.clip(min=1e-8)).mean()),
    }


def compare_one_video(
    model_a,
    model_b,
    video_path: Path,
    device: torch.device,
    scene_cut_cfg: dict,
    label_a: str,
    label_b: str,
) -> dict:
    frames_raw, frames = _prepare_frames(video_path, 100, 384, device)
    scene_cut_t, scene_cut_np = scene_cut_mask_from_frames(
        frames_raw, device, scene_cut_cfg,
    )

    enc_a, proj_a, meta_a = _encode_and_project(model_a, frames, scene_cut_t)
    enc_b, proj_b, meta_b = _encode_and_project(model_b, frames, scene_cut_t)

    M_a = int(meta_a["M"])
    M_b = int(meta_b["M"])
    kept_a = list(meta_a["kept_uids"])
    kept_b = list(meta_b["kept_uids"])

    # Pre-projection inputs should be identical (frozen upstream)
    id_proto_cos = None
    if M_a == M_b and kept_a == kept_b:
        pa = meta_a["id_protos"][:M_a].detach()
        pb = meta_b["id_protos"][:M_b].detach()
        id_proto_cos = float(F.cosine_similarity(pa, pb, dim=-1).mean().item())

    result = {
        "video": str(video_path),
        "video_name": video_path.stem,
        "label_a": label_a,
        "label_b": label_b,
        "M_a": M_a,
        "M_b": M_b,
        "kept_uids_a": kept_a,
        "kept_uids_b": kept_b,
        "inventory_match": (kept_a == kept_b and M_a == M_b),
        "n_scene_cuts": int(scene_cut_np.sum()),
        "pre_proj_id_proto_cos": id_proto_cos,
    }

    if not result["inventory_match"]:
        result["id_token"] = {"n_valid": 0, "skipped": "inventory mismatch"}
        result["state_token"] = {"n_valid": 0, "skipped": "inventory mismatch"}
        return result

    M = M_a
    id_a = proj_a["identity_tokens"][0, :M].cpu().numpy()
    id_b = proj_b["identity_tokens"][0, :M].cpu().numpy()
    id_mask_a = proj_a["id_mask"][0, :M].cpu().numpy()
    id_mask_b = proj_b["id_mask"][0, :M].cpu().numpy()

    st_a = proj_a["state_tokens"][0, :, :M].cpu().numpy()
    st_b = proj_b["state_tokens"][0, :, :M].cpu().numpy()
    st_mask_a = proj_a["state_mask"][0, :, :M].cpu().numpy()
    st_mask_b = proj_b["state_mask"][0, :, :M].cpu().numpy()

    result["id_token"] = _token_cosine_stats(id_a, id_mask_a, id_b, id_mask_b)
    result["state_token"] = _token_cosine_stats(st_a, st_mask_a, st_b, st_mask_b)

    # Per-uid breakdown for ID tokens
    per_uid_id = []
    for m, uid in enumerate(kept_a):
        if id_mask_a[m] > 0.5 and id_mask_b[m] > 0.5:
            va = torch.from_numpy(id_a[m])
            vb = torch.from_numpy(id_b[m])
            per_uid_id.append({
                "uid": uid,
                "cos": float(F.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item()),
                "norm_a": float(torch.linalg.norm(va).item()),
                "norm_b": float(torch.linalg.norm(vb).item()),
            })
    result["per_uid_id_cos"] = per_uid_id

    return result


def plot_summary(records: list[dict], save_path: Path, label_a: str, label_b: str):
    matched = [r for r in records if r.get("inventory_match")]
    if not matched:
        return

    names = [f"{r.get('type_name', '?')}\n{r['video_name'][:8]}" for r in matched]
    id_cos = [r["id_token"]["mean_cos"] for r in matched]
    st_cos = [r["state_token"]["mean_cos"] for r in matched]

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(10, len(names) * 1.2), 5))
    ax.bar(x - w / 2, id_cos, w, label="ID token", color="#55a868")
    ax.bar(x + w / 2, st_cos, w, label="State token", color="#4c72b0")
    ax.axhline(0.95, color="gray", ls="--", lw=1, alpha=0.7, label="cos=0.95 ref")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("mean cosine similarity")
    ax.set_ylim(0.85, 1.01)
    ax.set_title(f"Projected token cosine: {label_a} vs {label_b}\n(higher = more similar, lower = more projector change)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--checkpoint_a", required=True, help="Typically newer ckpt (epoch01)")
    ap.add_argument("--checkpoint_b", required=True, help="Typically older ckpt (epoch00)")
    ap.add_argument("--selection_file", default="outputs/viz_by_type/selection.json")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    scene_cut_cfg = scene_cut_cfg_from_config(cfg)

    label_a = Path(args.checkpoint_a).stem
    label_b = Path(args.checkpoint_b).stem

    logging.info(f"Loading {label_a} ...")
    model_a = load_vqa_model(args.config, args.checkpoint_a, device)
    logging.info(f"Loading {label_b} ...")
    model_b = load_vqa_model(args.config, args.checkpoint_b, device)

    selection = json.load(open(args.selection_file))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for t_str, item in sorted(selection.items(), key=lambda x: int(x[0])):
        t = int(t_str)
        vp = Path(item["video_path"])
        logging.info(f"type {t} {TYPE_NAMES.get(t, t)}: {vp.name}")
        rec = compare_one_video(
            model_a, model_b, vp, device, scene_cut_cfg, label_a, label_b,
        )
        rec["type"] = t
        rec["type_name"] = TYPE_NAMES.get(t, str(t))
        rec["question"] = item.get("question", "")
        records.append(rec)

    matched = [r for r in records if r["inventory_match"]]
    id_means = [r["id_token"]["mean_cos"] for r in matched if r["id_token"]["mean_cos"] is not None]
    st_means = [r["state_token"]["mean_cos"] for r in matched if r["state_token"]["mean_cos"] is not None]

    summary = {
        "checkpoint_a": args.checkpoint_a,
        "checkpoint_b": args.checkpoint_b,
        "label_a": label_a,
        "label_b": label_b,
        "n_videos": len(records),
        "n_inventory_match": len(matched),
        "aggregate": {
            "id_token_mean_cos": float(np.mean(id_means)) if id_means else None,
            "id_token_min_cos": float(np.min(id_means)) if id_means else None,
            "state_token_mean_cos": float(np.mean(st_means)) if st_means else None,
            "state_token_min_cos": float(np.min(st_means)) if st_means else None,
            "pre_proj_id_proto_cos_mean": float(np.mean([
                r["pre_proj_id_proto_cos"] for r in matched
                if r["pre_proj_id_proto_cos"] is not None
            ])) if matched else None,
        },
        "train_loss_reference": {
            "epoch00": 1.7782,
            "epoch01": 1.6879,
            "delta": -0.0903,
            "relative_drop_pct": 5.1,
        },
        "per_video": records,
    }

    with open(out_dir / "compare_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_summary(records, out_dir / "token_cosine_by_type.png", label_a, label_b)

    logging.info("=== Aggregate ===")
    agg = summary["aggregate"]
    logging.info(f"  ID token    mean cos: {agg['id_token_mean_cos']}")
    logging.info(f"  State token mean cos: {agg['state_token_mean_cos']}")
    logging.info(f"  Pre-proj id proto cos: {agg['pre_proj_id_proto_cos_mean']}")
    logging.info(f"Done → {out_dir}")


if __name__ == "__main__":
    main()
