#!/usr/bin/env python3
"""
Visualize Stage 3 temporal (state) tokens: J-segment aggregation per inventory object.

Each object in final inventory S yields 1 ID token + J state tokens (default J=8).
State tokens pool trajectory+observation features over uniform time segments.

Outputs per video:
  1. segment_timeline.png      — J segments on clip timeline (+ scene cuts)
  2. segment_coverage.png      — heatmap: object × segment visibility coverage
  3. state_token_norms.png     — projected state token L2 norms per segment
  4. segment_adjacent_cos.png  — adjacent-segment cosine (pooled traj features)
  5. ckpt_state_token_cos.png  — optional dual-ckpt projected-token cosine

Usage:
    python scripts/visualize_stage3_temporal_tokens.py \\
        --config configs/stage3_vqa.yaml \\
        --stage3_checkpoint /root/autodl-tmp/outputs/stage3_vqa_withoutlora/checkpoints/epoch01.ckpt \\
        --video /path/to/video.mp4 \\
        --output_dir outputs/temporal_token_diag

    # Compare projector output epoch00 vs epoch01
    python scripts/visualize_stage3_temporal_tokens.py \\
        --config configs/stage3_vqa.yaml \\
        --stage3_checkpoint .../epoch01.ckpt \\
        --checkpoint2 .../epoch00.ckpt \\
        --video /path/to/video.mp4 \\
        --output_dir outputs/temporal_token_compare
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
from visualize_stage3_inventory import (
    INV_COLORS,
    find_videos,
    load_vqa_model,
    scene_cut_cfg_from_config,
    scene_cut_mask_from_frames,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def _prepare_frames(video_path: Path, num_frames: int, image_size: int, device):
    frames_raw = load_video(str(video_path), num_frames=num_frames, image_size=image_size)
    frames = torch.from_numpy(frames_raw).float().permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    frames = ((frames - mean) / std).unsqueeze(0).to(device)
    return frames_raw, frames


def _encode_and_project(model, frames, scene_cut_t):
    with torch.no_grad():
        enc = model.encode_video(frames, scene_cut_mask=scene_cut_t)
        proj_out = model.projector(
            enc["slots_seq"],
            enc["states_seq"],
            enc["observations_seq"],
            enc["p_visible_seq"],
            enc["event_flags_seq"],
            enc["object_index_map"],
        )
        p_vis = enc["p_visible_seq"][0]
        state_feats = torch.cat([
            enc["states_seq"][0],
            enc["observations_seq"][0],
            p_vis.unsqueeze(-1),
            enc["event_flags_seq"][0],
        ], dim=-1)
        meta = model.projector.build_inventory_meta(
            enc["slots_seq"][0],
            state_feats,
            p_vis,
            enc["object_index_map"][0],
        )
    return enc, proj_out, meta


def _segment_bounds(segments: np.ndarray) -> list[tuple[int, int]]:
    return [(int(segments[j, 0]), int(segments[j, 1])) for j in range(segments.shape[0])]


def _pool_segment_features(
    obj_feats: torch.Tensor,
    obj_mask: torch.Tensor,
    segments: list[tuple[int, int]],
    traj_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-segment pooled traj features and visibility coverage (M, J)."""
    obj_feats = obj_feats.detach()
    obj_mask = obj_mask.detach()
    T, M, _ = obj_feats.shape
    J = len(segments)
    pooled = np.zeros((M, J, traj_dim), dtype=np.float32)
    coverage = np.zeros((M, J), dtype=np.float32)

    for j, (s, e) in enumerate(segments):
        e = min(e, T)
        s = max(0, min(s, T))
        if e <= s:
            continue
        seg_m = obj_mask[s:e]  # (len, M)
        coverage[:, j] = seg_m.mean(0).cpu().numpy()
        seg_f = obj_feats[s:e, :, :traj_dim]
        denom = seg_m.sum(0).clamp(min=1.0)
        num = (seg_f * seg_m.unsqueeze(-1)).sum(0)
        pooled[:, j] = (num / denom.unsqueeze(-1)).cpu().numpy()

    return pooled, coverage


def plot_segment_timeline(
    kept_uids: list[int],
    segments: list[tuple[int, int]],
    T: int,
    scene_cut: np.ndarray | None,
    save_path: Path,
):
    """One row per inventory object: colored segment bands on [0, T)."""
    J = len(segments)
    M = len(kept_uids)
    if M == 0:
        return

    fig, axes = plt.subplots(M, 1, figsize=(12, max(2.5, M * 0.55)), sharex=True)
    if M == 1:
        axes = [axes]

    seg_colors = plt.cm.viridis(np.linspace(0.15, 0.85, J))

    for row, uid in enumerate(kept_uids):
        ax = axes[row]
        ax.set_xlim(0, T)
        ax.set_ylim(0, 1)
        for j, (s, e) in enumerate(segments):
            ax.axvspan(s, e, color=seg_colors[j], alpha=0.55)
            mid = (s + e) / 2
            ax.text(mid, 0.5, f"s{j}", ha="center", va="center", fontsize=7, color="white")
        if scene_cut is not None and len(scene_cut) == T - 1:
            for t in range(1, T):
                if scene_cut[t - 1]:
                    ax.axvline(t - 0.5, color="red", ls="--", lw=1.0, alpha=0.8)
        ax.set_ylabel(f"u{uid}", fontsize=9, rotation=0, labelpad=28)
        ax.set_yticks([])

    axes[-1].set_xlabel("frame t")
    fig.suptitle(
        f"Uniform temporal segments (J={J}) per inventory object\n"
        "red dashed = scene cut",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_segment_coverage(
    kept_uids: list[int],
    coverage: np.ndarray,
    save_path: Path,
):
    """Heatmap: fraction of frames in segment where object is visible."""
    M, J = coverage.shape
    if M == 0:
        return

    fig, ax = plt.subplots(figsize=(max(8, J * 0.9), max(3, M * 0.45)))
    im = ax.imshow(coverage, aspect="auto", cmap="YlGn", vmin=0, vmax=1)
    ax.set_xticks(np.arange(J))
    ax.set_xticklabels([f"seg{j}" for j in range(J)])
    ax.set_yticks(np.arange(M))
    ax.set_yticklabels([f"u{u}" for u in kept_uids])
    ax.set_xlabel("temporal segment")
    ax.set_ylabel("inventory object")
    ax.set_title("Segment visibility coverage (mean obj_mask in [t_start, t_end))")
    plt.colorbar(im, ax=ax, label="coverage")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_state_token_norms(
    kept_uids: list[int],
    state_tokens: np.ndarray,
    state_mask: np.ndarray,
    save_path: Path,
):
    """Grouped bar: L2 norm of projected state token per (object, segment)."""
    J, M, D = state_tokens.shape
    if M == 0:
        return

    norms = np.linalg.norm(state_tokens, axis=-1)  # (J, M)
    norms = norms * state_mask  # zero inactive

    x = np.arange(J)
    width = 0.8 / max(M, 1)
    fig, ax = plt.subplots(figsize=(max(8, J * 0.9), 4.5))

    for m, uid in enumerate(kept_uids):
        offset = (m - M / 2 + 0.5) * width
        color = INV_COLORS[uid % len(INV_COLORS)]
        ax.bar(x + offset, norms[:, m], width, label=f"u{uid}", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels([f"seg{j}" for j in range(J)])
    ax.set_ylabel("||state_token||_2")
    ax.set_title("Projected state token norms per segment (after projector MLP)")
    ax.legend(fontsize=7, ncol=min(M, 4))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _adjacent_segment_cos_row(
    pooled: np.ndarray,
    coverage: np.ndarray,
    m: int,
    J: int,
    min_coverage: float = 0.1,
) -> list[float | None]:
    row: list[float | None] = []
    for j in range(J - 1):
        if coverage[m, j] < min_coverage or coverage[m, j + 1] < min_coverage:
            row.append(None)
            continue
        v0 = torch.from_numpy(pooled[m, j]).unsqueeze(0)
        v1 = torch.from_numpy(pooled[m, j + 1]).unsqueeze(0)
        row.append(float(F.cosine_similarity(v0, v1).item()))
    return row


def plot_adjacent_segment_cosine(
    kept_uids: list[int],
    pooled: np.ndarray,
    coverage: np.ndarray,
    save_path: Path,
    min_coverage: float = 0.1,
):
    """Adjacent-segment cosine of pooled traj features (pre-projection)."""
    M, J, _ = pooled.shape
    if M == 0 or J < 2:
        return

    cosines = np.full((M, J - 1), np.nan, dtype=np.float32)
    for m in range(M):
        for j, val in enumerate(_adjacent_segment_cos_row(pooled, coverage, m, J, min_coverage)):
            if val is not None:
                cosines[m, j] = val

    fig, ax = plt.subplots(figsize=(max(8, (J - 1) * 0.9), max(3, M * 0.45)))
    im = ax.imshow(cosines, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(J - 1))
    ax.set_xticklabels([f"s{j}→s{j+1}" for j in range(J - 1)])
    ax.set_yticks(np.arange(M))
    ax.set_yticklabels([f"u{u}" for u in kept_uids])
    ax.set_title("Adjacent segment cosine (pooled traj, pre-projection)")
    plt.colorbar(im, ax=ax, label="cosine")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_ckpt_state_token_cosine(
    kept_uids: list[int],
    tok_a: np.ndarray,
    mask_a: np.ndarray,
    tok_b: np.ndarray,
    mask_b: np.ndarray,
    label_a: str,
    label_b: str,
    save_path: Path,
):
    """Cosine between projected state tokens from two checkpoints."""
    J, M, _ = tok_a.shape
    if M == 0:
        return

    cos_mat = np.full((M, J), np.nan, dtype=np.float32)
    for m in range(M):
        for j in range(J):
            if mask_a[j, m] < 0.5 or mask_b[j, m] < 0.5:
                continue
            va = torch.from_numpy(tok_a[j, m])
            vb = torch.from_numpy(tok_b[j, m])
            cos_mat[m, j] = float(F.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item())

    fig, ax = plt.subplots(figsize=(max(8, J * 0.9), max(3, M * 0.45)))
    im = ax.imshow(cos_mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(np.arange(J))
    ax.set_xticklabels([f"seg{j}" for j in range(J)])
    ax.set_yticks(np.arange(M))
    ax.set_yticklabels([f"u{u}" for u in kept_uids])
    ax.set_title(f"Projected state-token cosine: {label_a} vs {label_b}")
    plt.colorbar(im, ax=ax, label="cosine")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def process_video(
    model,
    video_path: Path,
    output_dir: Path,
    num_frames: int,
    image_size: int,
    device: torch.device,
    scene_cut_cfg: dict,
    model2=None,
    ckpt_labels: tuple[str, str] = ("ckpt1", "ckpt2"),
):
    vid_id = video_path.stem
    out = output_dir / vid_id
    out.mkdir(parents=True, exist_ok=True)

    frames_raw, frames = _prepare_frames(video_path, num_frames, image_size, device)
    scene_cut_t, scene_cut_np = scene_cut_mask_from_frames(
        frames_raw, device, scene_cut_cfg,
    )

    enc, proj_out, meta = _encode_and_project(model, frames, scene_cut_t)

    kept_uids = list(meta["kept_uids"])
    M = int(meta["M"])
    J = int(model.projector.num_segments)
    T = int(enc["slots_seq"].shape[1])

    segments_np = proj_out["segments"][0].cpu().numpy()
    segs = _segment_bounds(segments_np)

    obj_feats = meta["obj_feats"][:, :M]  # (T, M) — trim padded max_objects cols
    obj_mask = meta["obj_mask"][:, :M]
    traj_dim = int(model.projector.traj_dim)

    pooled, coverage = _pool_segment_features(obj_feats, obj_mask, segs, traj_dim)

    # state_tokens are stored in max_objects layout; keep only final |S| columns
    st_tok = proj_out["state_tokens"][0, :, :M].cpu().numpy()   # (J, M, D)
    st_mask = proj_out["state_mask"][0, :, :M].cpu().numpy()   # (J, M)

    plot_segment_timeline(kept_uids, segs, T, scene_cut_np, out / "1_segment_timeline.png")
    plot_segment_coverage(kept_uids, coverage, out / "2_segment_coverage.png")
    plot_state_token_norms(kept_uids, st_tok, st_mask, out / "3_state_token_norms.png")
    plot_adjacent_segment_cosine(
        kept_uids, pooled, coverage, out / "4_segment_adjacent_cos.png",
    )

    ckpt_compare = None
    if model2 is not None:
        _, proj_out2, meta2 = _encode_and_project(model2, frames, scene_cut_t)
        if meta2["kept_uids"] == kept_uids and int(meta2["M"]) == M:
            st_tok2 = proj_out2["state_tokens"][0, :, :M].cpu().numpy()
            st_mask2 = proj_out2["state_mask"][0, :, :M].cpu().numpy()
            plot_ckpt_state_token_cosine(
                kept_uids, st_tok, st_mask, st_tok2, st_mask2,
                ckpt_labels[0], ckpt_labels[1],
                out / "5_ckpt_state_token_cos.png",
            )
            valid = (st_mask > 0.5) & (st_mask2 > 0.5)
            if valid.any():
                va = torch.from_numpy(st_tok[valid])
                vb = torch.from_numpy(st_tok2[valid])
                mean_cos = float(
                    F.cosine_similarity(va, vb, dim=-1).mean().item()
                )
            else:
                mean_cos = None
            ckpt_compare = {
                "label_a": ckpt_labels[0],
                "label_b": ckpt_labels[1],
                "mean_state_token_cos": mean_cos,
                "kept_uids_match": True,
            }
        else:
            logging.warning(
                f"  ckpt compare skipped: kept_uids differ "
                f"{kept_uids} vs {meta2['kept_uids']}"
            )
            ckpt_compare = {
                "kept_uids_match": False,
                "uids_a": kept_uids,
                "uids_b": list(meta2["kept_uids"]),
            }

    summary = {
        "video": str(video_path),
        "T": T,
        "J": J,
        "M": M,
        "n_scene_cuts": int(scene_cut_np.sum()),
        "kept_uids": kept_uids,
        "segments": [{"seg": j, "t_start": s, "t_end": e} for j, (s, e) in enumerate(segs)],
        "segment_coverage": {
            f"u{uid}": coverage[m].tolist()
            for m, uid in enumerate(kept_uids)
        },
        "state_token_norms": {
            f"u{uid}": [
                float(np.linalg.norm(st_tok[j, m])) if st_mask[j, m] > 0.5 else 0.0
                for j in range(J)
            ]
            for m, uid in enumerate(kept_uids)
        },
        "adjacent_segment_cos": {
            f"u{uid}": _adjacent_segment_cos_row(pooled, coverage, m, J)
            for m, uid in enumerate(kept_uids)
        },
        "ckpt_compare": ckpt_compare,
    }

    with open(out / "temporal_tokens.json", "w") as f:
        json.dump(summary, f, indent=2)

    logging.info(
        f"  |S|={M}, J={J}, scene_cuts={summary['n_scene_cuts']} "
        f"→ {out}"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Visualize Stage 3 temporal state tokens")
    parser.add_argument("--config", default="configs/stage3_vqa.yaml")
    ckpt = parser.add_mutually_exclusive_group(required=True)
    ckpt.add_argument("--stage3_checkpoint", default=None)
    ckpt.add_argument("--stage2_checkpoint", default=None)
    parser.add_argument(
        "--checkpoint2", default=None,
        help="Optional second ckpt to compare projected state tokens (e.g. epoch00)",
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--num", type=int, default=5)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_frames", type=int, default=100)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    scene_cut_cfg = scene_cut_cfg_from_config(cfg)

    ckpt_path = args.stage3_checkpoint or args.stage2_checkpoint
    label_a = Path(ckpt_path).stem
    model = load_vqa_model(args.config, ckpt_path, device)

    model2 = None
    label_b = None
    if args.checkpoint2:
        label_b = Path(args.checkpoint2).stem
        model2 = load_vqa_model(args.config, args.checkpoint2, device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vids = find_videos(Path(args.video), args.num)
    logging.info(f"Processing {len(vids)} video(s)")

    all_summaries = []
    for vp in vids:
        logging.info(f"=== {vp.name} ===")
        try:
            all_summaries.append(
                process_video(
                    model, vp, out_dir, args.num_frames, args.image_size, device,
                    scene_cut_cfg,
                    model2=model2,
                    ckpt_labels=(label_a, label_b or "ckpt2"),
                )
            )
        except Exception as e:
            logging.warning(f"  failed: {e}")

    if all_summaries:
        with open(out_dir / "all_temporal_tokens.json", "w") as f:
            json.dump(all_summaries, f, indent=2)
    logging.info(f"Done → {out_dir}")


if __name__ == "__main__":
    main()
