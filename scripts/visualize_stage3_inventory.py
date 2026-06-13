"""
Visualize Stage 3 clip-level inventory S: which SA slots map to each object.

Stage 3 builds inventory S from ``object_index_map`` (clip-level object IDs from
Memory Bank re-ID / new-object events), then aggregates slot features per object
for typed LLM tokens.

This script shows:
  1. object_index_map heatmap  (time × slot → object uid)
  2. Per-slot timeline of assigned object uid
  3. Final inventory S table: uid → contributing slot indices, importance, in_S?
  4. Importance bar (in S vs pruned)
  5. Summary panel at last visible frame
  6. Per-object first-activation segmentation (slot mask on video frame)

Usage (Stage 3 ckpt, no LLM loaded):
    python scripts/visualize_stage3_inventory.py \\
        --config configs/stage3_vqa.yaml \\
        --stage3_checkpoint outputs/stage3_vqa_m11_s8/checkpoints/epoch02.ckpt \\
        --video /path/to/videos \\
        --num 5 \\
        --output_dir outputs/stage3_inv_diag

``--video`` may be a directory (process first ``--num`` videos) or a single file.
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from PIL import Image

from data.video_chatgpt_dataset import load_video
from models.narrative.vqa_model import SlotNarrativeVQAModel
from utils.config import load_config
from visualize_stage1 import plot_per_slot_soft_attention

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

# Distinct colors for inventory objects (up to 16)
INV_COLORS = np.array(
    [
        [228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163],
        [255, 127, 0], [255, 255, 51], [166, 86, 40], [247, 129, 191],
        [153, 153, 153], [0, 204, 204], [204, 0, 204], [0, 0, 0],
        [102, 194, 165], [252, 141, 98], [141, 160, 203], [231, 138, 195],
    ],
    dtype=np.float32,
) / 255.0

SLOT_COLORS = np.array(
    [
        [228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163],
        [255, 127, 0], [255, 255, 51], [166, 86, 40], [247, 129, 191],
        [153, 153, 153], [0, 204, 204], [204, 0, 204],
    ],
    dtype=np.float32,
) / 255.0


def _stage2_config_from_yaml(cfg) -> dict:
    d = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    return {
        "model": d.get("model", {}),
        "observation": d.get("observation", {}),
        "trajectory_encoder": d.get("trajectory_encoder", {}),
        "presence": d.get("presence", {}),
        "memory": d.get("memory", {}),
    }


def _sync_projector_dims(projector_cfg: dict, stage2_cfg: dict) -> dict:
    pc = dict(projector_cfg)
    m = stage2_cfg.get("model", {})
    sa = m.get("slot_attention", {})
    traj = stage2_cfg.get("trajectory_encoder", {})
    obs = stage2_cfg.get("observation", {})
    pc.setdefault("slot_dim", sa.get("slot_dim", 256))
    pc.setdefault("traj_dim", traj.get("output_dim", 64))
    # observation dim: 12 + 6 + 8 when motion+morphology on
    obs_dim = 12
    if obs.get("enable_motion", True):
        obs_dim += 6
    if obs.get("enable_morphology", True):
        obs_dim += 8
    pc.setdefault("obs_dim", obs_dim)
    return pc


def load_vqa_model(
    config_path: str,
    checkpoint_path: str,
    device: torch.device,
) -> SlotNarrativeVQAModel:
    cfg = load_config(config_path)
    stage2_cfg = _stage2_config_from_yaml(cfg)
    projector_cfg = _sync_projector_dims(cfg.get("projector", {}), stage2_cfg)

    model = SlotNarrativeVQAModel(
        stage2_config=stage2_cfg,
        projector_config=projector_cfg,
    )

    logging.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)

    mapped = {}
    for k, v in state_dict.items():
        if k.startswith("vqa_model."):
            mapped[k[len("vqa_model."):]] = v
        elif k.startswith("model."):
            mapped["visual_encoder." + k[len("model."):]] = v
        elif k.startswith(("trajectory_encoder.", "presence_estimator.",
                           "obs_extractor.", "attn_stats.", "memory.")):
            mapped[k] = v

    # Drop shape-mismatched keys (strict=False does NOT tolerate size
    # mismatches, only missing/unexpected). This happens when a checkpoint
    # trained under a different projector config is loaded — e.g. an old
    # identity_source="slot" checkpoint (id_norm 256-d) under the current
    # identity_source="pooled_patch" config (id_norm 1152-d). Diagnostic
    # scripts that only use encode_video (probe, uid/re-ID audit) never call
    # the mismatched projector heads, so loading the rest is safe; the dropped
    # modules stay randomly initialized.
    model_state = model.state_dict()
    dropped = []
    for k in list(mapped.keys()):
        if k in model_state and mapped[k].shape != model_state[k].shape:
            dropped.append(
                f"{k}: ckpt{tuple(mapped[k].shape)} vs model{tuple(model_state[k].shape)}")
            del mapped[k]
    if dropped:
        logging.warning(
            f"  dropped {len(dropped)} shape-mismatched keys (config/ckpt "
            f"projector mismatch — fine for encode_video-only diagnostics, "
            f"NOT fine if this script uses the projector heads):")
        for d in dropped[:6]:
            logging.warning(f"    {d}")

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    logging.info(
        f"  mapped {len(mapped)} keys; missing={len(missing)}, unexpected={len(unexpected)}"
    )
    if missing[:3]:
        logging.info(f"  sample missing: {missing[:3]}")
    return model.to(device).eval()


def _uid_cmap(max_uid: int):
    """Colormap for object uids 0..max_uid; -1 rendered separately."""
    n = max(max_uid + 1, 1)
    colors = INV_COLORS[:n]
    if n > len(colors):
        extra = np.random.rand(n - len(colors), 3)
        colors = np.vstack([colors, extra])
    return ListedColormap(colors)


def plot_object_index_map(
    obj_map: np.ndarray,
    save_path: Path,
    reid: np.ndarray | None = None,
    new_obj: np.ndarray | None = None,
):
    """Heatmap: time × slot, color = clip-level object uid (-1 = inactive)."""
    T, K = obj_map.shape
    display = obj_map.astype(np.float32).copy()
    display[display < 0] = np.nan

    vmax = max(int(np.nanmax(display)) if np.any(~np.isnan(display)) else 0, 0)
    fig, ax = plt.subplots(figsize=(max(10, K * 0.5), max(5, T * 0.12)))
    im = ax.imshow(
        display.T,
        aspect="auto",
        cmap=_uid_cmap(vmax),
        vmin=0,
        vmax=max(vmax, 0.01),
        interpolation="nearest",
    )
    ax.set_xlabel("frame t")
    ax.set_ylabel("slot k")
    ax.set_yticks(np.arange(K))
    ax.set_title(
        "object_index_map (clip-level object ID per slot)\n"
        "Each row = one SA slot; color changes when slot tracks a different object"
    )
    plt.colorbar(im, ax=ax, label="object uid u")

    if reid is not None:
        for t in range(T):
            for k in range(K):
                if reid[t, k] > 0.5:
                    ax.plot(t, k, "w*", markersize=6)
    if new_obj is not None:
        for t in range(T):
            for k in range(K):
                if new_obj[t, k] > 0.5:
                    ax.plot(t, k, "kx", markersize=5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_slot_uid_timelines(obj_map: np.ndarray, save_path: Path):
    """Per-slot line plot of assigned object uid over time."""
    T, K = obj_map.shape
    fig, ax = plt.subplots(figsize=(12, max(4, K * 0.35)))
    for k in range(K):
        y = obj_map[:, k].astype(np.float32)
        y[y < 0] = np.nan
        ax.plot(np.arange(T), y, "o-", color=SLOT_COLORS[k % len(SLOT_COLORS)],
                alpha=0.8, label=f"slot {k}", markersize=3)
    ax.set_xlabel("frame t")
    ax.set_ylabel("object uid u (-1 = invisible)")
    ax.set_title("Per-slot object ID assignment over the clip")
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_inventory_table(meta: dict, save_path: Path):
    """Text table: final inventory S and all clip objects."""
    fig, ax = plt.subplots(figsize=(14, max(3, 0.45 * (len(meta["membership"]) + 4))))
    ax.axis("off")

    lines = [
        "Clip-level inventory S (Stage 3 typed token projector input)",
        f"  Raw unique objects U = {meta['U']}  |  Final |S| = M = {meta['M']}  "
        f"(max_objects cap = projector limit)",
        "",
        f"{'in S':>4}  {'uid':>4}  {'importance':>10}  {'slots k':>12}  "
        f"{'#assign':>8}  {'vis_fr':>6}  {'last_k':>6}  {'last_t':>6}",
        "-" * 72,
    ]
    for m in sorted(meta["membership"], key=lambda x: -x["importance"]):
        flag = "YES" if m["in_final_S"] else "no"
        slots_s = ",".join(str(s) for s in m["slot_indices"]) or "-"
        lines.append(
            f"{flag:>4}  {m['uid']:>4}  {m['importance']:>10.2f}  {slots_s:>12}  "
            f"{m['n_assignments']:>8}  {m['visible_frames']:>6}  "
            f"{m['last_slot']:>6}  {m['last_visible_t']:>6}"
        )
    if meta["dropped_uids"]:
        lines.append("")
        lines.append(f"Dropped uids (pruned, not in S): {meta['dropped_uids']}")

    lines.extend([
        "",
        "Legend:",
        "  uid       = clip-level object ID from Memory Bank + object_index_map",
        "  slots k   = SA slot indices that ever carried this uid",
        "  last_k    = slot index at last visible frame for this object",
        "  in S      = kept after importance top-M (feeds LLM identity tokens)",
    ])

    ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes,
            fontsize=9, verticalalignment="top", fontfamily="monospace")
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def _patch_grid(n_patches: int, spatial_size: int) -> tuple[int, int]:
    hp = wp = spatial_size
    if hp * wp != n_patches:
        side = int(round(n_patches ** 0.5))
        if side * side == n_patches:
            hp = wp = side
        else:
            hp, wp = 1, n_patches
    return hp, wp


def _resize_attn_patch(attn_1d: np.ndarray, hp: int, wp: int, h: int, w: int) -> np.ndarray:
    """(N,) patch attention → (H, W) in [0, 1]."""
    attn_2d = attn_1d.reshape(hp, wp)
    img = Image.fromarray(
        (attn_2d * 255 / max(float(attn_2d.max()), 1e-6)).astype(np.uint8)
    )
    img = img.resize((w, h), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def find_first_activation(
    obj_map: np.ndarray,
    p_visible: np.ndarray,
    uid: int,
    slot_indices: list[int],
    vis_thresh: float = 0.5,
) -> tuple[int, int]:
    """First frame (t, slot k) where inventory object ``uid`` becomes visible."""
    slot_set = set(int(s) for s in slot_indices)
    for t in range(obj_map.shape[0]):
        for k in sorted(slot_set):
            if int(obj_map[t, k]) == uid and p_visible[t, k] > vis_thresh:
                return int(t), int(k)
    for t in range(obj_map.shape[0]):
        for k in sorted(slot_set):
            if int(obj_map[t, k]) == uid:
                return int(t), int(k)
    if slot_indices:
        return 0, int(slot_indices[0])
    return 0, 0


def _slot_mask_from_attention(
    attn_vec: np.ndarray,
    hp: int,
    wp: int,
    h: int,
    w: int,
    thresh_ratio: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Soft attention (H,W) and binary mask for one slot."""
    soft = _resize_attn_patch(attn_vec, hp, wp, h, w)
    peak = float(soft.max())
    thr = max(peak * thresh_ratio, 1e-4)
    binary = soft >= thr
    return soft, binary


def plot_inventory_first_activate_segmentation(
    frames_raw: np.ndarray,
    attention_norm: np.ndarray,
    obj_map: np.ndarray,
    p_visible: np.ndarray,
    meta: dict,
    spatial_size: int,
    save_path: Path,
    vis_thresh: float = 0.5,
    mask_thresh_ratio: float = 0.25,
):
    """
    For each object in final inventory S, show its slot mask on the frame where
    it first activates (first visible assignment in object_index_map).
    """
    T, K, n_patches = attention_norm.shape
    h, w = frames_raw.shape[1:3]
    hp, wp = _patch_grid(n_patches, spatial_size)

    kept = sorted(
        [m for m in meta["membership"] if m["in_final_S"]],
        key=lambda x: x["uid"],
    )
    m_count = len(kept)
    if m_count == 0:
        return []

    fig, axes = plt.subplots(m_count, 3, figsize=(10, 3.2 * m_count))
    if m_count == 1:
        axes = axes[None, :]

    activation_records = []

    for row, memb in enumerate(kept):
        uid = memb["uid"]
        t_act, k_act = find_first_activation(
            obj_map, p_visible, uid, memb["slot_indices"], vis_thresh,
        )
        activation_records.append({
            "uid": uid,
            "first_activate_t": t_act,
            "first_activate_slot": k_act,
        })

        frame = frames_raw[t_act]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        color = INV_COLORS[uid % len(INV_COLORS)]
        soft, binary = _slot_mask_from_attention(
            attention_norm[t_act, k_act], hp, wp, h, w, mask_thresh_ratio,
        )

        seg_rgb = np.zeros((h, w, 3), dtype=np.float32)
        seg_rgb[binary] = color
        overlay = (
            frame.astype(np.float32) * 0.45
            + seg_rgb * 255.0 * 0.55
        ).clip(0, 255).astype(np.uint8)

        ax0, ax1, ax2 = axes[row, 0], axes[row, 1], axes[row, 2]
        ax0.imshow(frame)
        ax0.set_title(f"u{uid} first activate  t={t_act}  slot k={k_act}", fontsize=9)
        ax0.set_xticks([])
        ax0.set_yticks([])

        ax1.imshow(seg_rgb)
        ax1.set_title("slot mask (patch attention)", fontsize=9)
        ax1.set_xticks([])
        ax1.set_yticks([])

        ax2.imshow(overlay)
        ax2.set_title("overlay", fontsize=9)
        ax2.set_xticks([])
        ax2.set_yticks([])

        if row == 0:
            ax0.set_ylabel("frame", fontsize=9)
            ax1.set_ylabel("segmentation", fontsize=9)
            ax2.set_ylabel("overlay", fontsize=9)

    fig.suptitle(
        "Final inventory S — each object's slot mask at first activation frame\n"
        "(patch-normalized attention for the assigned SA slot k)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return activation_records


def plot_inventory_first_activate_mosaic(
    frames_raw: np.ndarray,
    attention_norm: np.ndarray,
    obj_map: np.ndarray,
    p_visible: np.ndarray,
    meta: dict,
    spatial_size: int,
    save_path: Path,
    vis_thresh: float = 0.5,
    mask_thresh_ratio: float = 0.25,
):
    """Single-column mosaic: overlay only, one panel per inventory object."""
    _, _, n_patches = attention_norm.shape
    h, w = frames_raw.shape[1:3]
    hp, wp = _patch_grid(n_patches, spatial_size)

    kept = sorted(
        [m for m in meta["membership"] if m["in_final_S"]],
        key=lambda x: x["uid"],
    )
    m_count = len(kept)
    if m_count == 0:
        return

    cols = min(4, m_count)
    rows = int(np.ceil(m_count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.5 * rows))
    axes = np.atleast_2d(axes)

    for idx, memb in enumerate(kept):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        uid = memb["uid"]
        t_act, k_act = find_first_activation(
            obj_map, p_visible, uid, memb["slot_indices"], vis_thresh,
        )
        frame = frames_raw[t_act]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        color = INV_COLORS[uid % len(INV_COLORS)]
        _, binary = _slot_mask_from_attention(
            attention_norm[t_act, k_act], hp, wp, h, w, mask_thresh_ratio,
        )
        seg_rgb = np.zeros((h, w, 3), dtype=np.float32)
        seg_rgb[binary] = color
        overlay = (
            frame.astype(np.float32) * 0.45
            + seg_rgb * 255.0 * 0.55
        ).clip(0, 255).astype(np.uint8)

        ax.imshow(overlay)
        ax.set_title(f"u{uid}  t={t_act}  k={k_act}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    for idx in range(m_count, rows * cols):
        r, c = divmod(idx, cols)
        axes[r, c].axis("off")

    fig.suptitle("Inventory S — first-activation slot overlays", fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_final_frame_inventory(
    frames: np.ndarray,
    obj_map: np.ndarray,
    p_visible: np.ndarray,
    meta: dict,
    save_path: Path,
    t: int | None = None,
):
    """Last (or chosen) frame: color each slot by inventory uid; list final S."""
    T, K = obj_map.shape
    if t is None:
        t = T - 1
        for tt in range(T - 1, -1, -1):
            if (obj_map[tt] >= 0).any():
                t = tt
                break

    t = int(np.clip(t, 0, T - 1))
    if frames.ndim == 4:
        frame = frames[t]
    else:
        frame = frames
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    H, W = frame.shape[:2]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(frame)
    axes[0].set_title(f"frame t={t}")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    uid_at_t = obj_map[t]
    kept_set = set(meta["kept_uids"])
    for k in range(K):
        uid = int(uid_at_t[k])
        if uid < 0 or p_visible[t, k] < 0.5:
            continue
        color = INV_COLORS[uid % len(INV_COLORS)]
        # approximate slot position from membership last_slot — centroid not stored here
        y_pos = 20 + k * (H - 40) // max(K, 1)
        axes[0].text(
            10, y_pos, f"k={k}→u{uid}" + ("∈S" if uid in kept_set else ""),
            color=color, fontsize=9, fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
        )

    axes[1].axis("off")
    rows = [f"Final inventory S at t={t} (|S|={meta['M']}):"]
    for uid in meta["kept_uids"]:
        m = next(x for x in meta["membership"] if x["uid"] == uid)
        slots = m["slot_indices"]
        active = [k for k in slots if uid_at_t[k] == uid and p_visible[t, k] > 0.5]
        rows.append(
            f"  u{uid}: slots={slots}  active@t={active or '—'}  "
            f"importance={m['importance']:.1f}"
        )
    axes[1].text(0, 1, "\n".join(rows), fontsize=10, fontfamily="monospace",
                 va="top", transform=axes[1].transAxes)

    patches = [
        mpatches.Patch(color=INV_COLORS[u % len(INV_COLORS)], label=f"object u{u}")
        for u in meta["kept_uids"]
    ]
    if patches:
        axes[0].legend(handles=patches, loc="lower right", fontsize=7)

    fig.suptitle(
        "Which SA slots feed each inventory object at end of clip",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_importance_bar(meta: dict, save_path: Path):
    """Bar chart of importance; highlight kept vs dropped."""
    ms = sorted(meta["membership"], key=lambda x: x["uid"])
    uids = [m["uid"] for m in ms]
    imp = [m["importance"] for m in ms]
    colors = [
        INV_COLORS[m["uid"] % len(INV_COLORS)] if m["in_final_S"] else [0.8, 0.8, 0.8]
        for m in ms
    ]
    fig, ax = plt.subplots(figsize=(max(8, len(uids) * 0.5), 4))
    ax.bar([f"u{u}" for u in uids], imp, color=colors)
    ax.set_ylabel("importance")
    ax.set_title("Object importance (colored = in final S, gray = dropped)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def process_video(
    model: SlotNarrativeVQAModel,
    video_path: Path,
    output_dir: Path,
    num_frames: int,
    image_size: int,
    device: torch.device,
    soft_frame: int | None = None,
    per_slot_files: bool = False,
):
    vid_id = video_path.stem
    out = output_dir / vid_id
    out.mkdir(parents=True, exist_ok=True)

    frames_raw = load_video(str(video_path), num_frames=num_frames, image_size=image_size)
    frames = torch.from_numpy(frames_raw).float().permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    frames = ((frames - mean) / std).unsqueeze(0).to(device)

    enc = model.encode_video(frames)
    B, T, K = enc["object_index_map"].shape

    obj_map = enc["object_index_map"][0].cpu().numpy()
    p_vis = enc["p_visible_seq"][0].cpu().numpy()
    reid = enc["reid_events"][0].cpu().numpy()
    new_obj = enc["new_object_events"][0].cpu().numpy()
    slots = enc["slots_seq"][0]
    states = enc["states_seq"][0]
    obs = enc["observations_seq"][0]
    ev = enc["event_flags_seq"][0]

    state_feats = torch.cat([
        states, obs,
        torch.from_numpy(p_vis).to(device=slots.device, dtype=slots.dtype).unsqueeze(-1),
        ev,
    ], dim=-1)

    meta = model.projector.build_inventory_meta(
        slots,
        state_feats,
        torch.from_numpy(p_vis).to(device=slots.device, dtype=slots.dtype),
        enc["object_index_map"][0],
    )

    logging.info(
        f"  U={meta['U']} clip objects → |S|={meta['M']} in inventory; "
        f"kept uids={meta['kept_uids']}"
    )
    for m in meta["membership"]:
        if m["in_final_S"]:
            logging.info(
                f"    S[u{m['uid']}]: slots {m['slot_indices']} "
                f"(last_slot={m['last_slot']})"
            )

    plot_object_index_map(obj_map, out / "1_object_index_map.png", reid, new_obj)
    plot_slot_uid_timelines(obj_map, out / "2_slot_uid_timelines.png")
    plot_inventory_table(meta, out / "3_inventory_table.png")
    plot_importance_bar(meta, out / "4_importance_bar.png")
    plot_final_frame_inventory(
        frames_raw, obj_map, p_vis, meta, out / "5_final_frame_slots.png",
    )

    attn_norm = enc["attention_normalized"][0].cpu().numpy()
    logging.info("  plotting per-slot soft attention (attention_normalized)...")
    plot_per_slot_soft_attention(
        frames_raw,
        attn_norm,
        model.spatial_size,
        out / "8_per_slot_soft_attention.png",
        frame_idx=soft_frame,
        save_per_slot_dir=out / "soft_slots" if per_slot_files else None,
    )
    vis_thresh = float(model.projector.visibility_threshold)
    act_records = plot_inventory_first_activate_segmentation(
        frames_raw,
        attn_norm,
        obj_map,
        p_vis,
        meta,
        model.spatial_size,
        out / "6_inventory_first_activate_seg.png",
        vis_thresh=vis_thresh,
    )
    plot_inventory_first_activate_mosaic(
        frames_raw,
        attn_norm,
        obj_map,
        p_vis,
        meta,
        model.spatial_size,
        out / "7_inventory_first_activate_mosaic.png",
        vis_thresh=vis_thresh,
    )

    summary = {
        "video": str(video_path),
        "T": int(T),
        "K": int(K),
        "U": meta["U"],
        "M": meta["M"],
        "kept_uids": meta["kept_uids"],
        "dropped_uids": meta["dropped_uids"],
        "inventory": [
            {
                "uid": m["uid"],
                "in_final_S": m["in_final_S"],
                "slot_indices": m["slot_indices"],
                "last_slot": m["last_slot"],
                "importance": m["importance"],
                **(
                    next(
                        (
                            {
                                "first_activate_t": r["first_activate_t"],
                                "first_activate_slot": r["first_activate_slot"],
                            }
                            for r in (act_records or [])
                            if r["uid"] == m["uid"]
                        ),
                        {},
                    )
                    if m["in_final_S"]
                    else {}
                ),
            }
            for m in meta["membership"]
        ],
    }
    with open(out / "inventory.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(out / "summary.txt", "w") as f:
        f.write(f"Video: {video_path}\n")
        f.write(f"Frames: {T}, Slots: {K}\n")
        f.write(f"Clip objects U={meta['U']}, final inventory |S|={meta['M']}\n\n")
        f.write("Final inventory S (object uid → SA slot indices):\n")
        for uid in meta["kept_uids"]:
            m = next(x for x in meta["membership"] if x["uid"] == uid)
            rec = next((r for r in (act_records or []) if r["uid"] == uid), None)
            line = (
                f"  u{uid}: slots={m['slot_indices']}  "
                f"last_slot={m['last_slot']}  importance={m['importance']:.2f}"
            )
            if rec is not None:
                line += (
                    f"  first_activate=t{rec['first_activate_t']}"
                    f"/k{rec['first_activate_slot']}"
                )
            f.write(line + "\n")
        if meta["dropped_uids"]:
            f.write(f"\nPruned (not in S): {meta['dropped_uids']}\n")

    return summary


def find_videos(video_path: Path, n: int) -> list[Path]:
    """Resolve ``--video`` to up to ``n`` video paths (directory or single file)."""
    if video_path.is_file():
        return [video_path]

    if not video_path.is_dir():
        raise FileNotFoundError(f"--video not found: {video_path}")

    candidates: list[Path] = []
    for ext in (".mp4", ".avi", ".mkv", ".webm"):
        candidates.extend(sorted(video_path.glob(f"*{ext}")))
    if not candidates:
        raise FileNotFoundError(f"No videos found in {video_path}")

    if n <= 0:
        return candidates
    return candidates[:n]


def main():
    parser = argparse.ArgumentParser(description="Visualize Stage 3 inventory S")
    parser.add_argument("--config", default="configs/stage3_vqa.yaml")
    ckpt = parser.add_mutually_exclusive_group(required=True)
    ckpt.add_argument("--stage3_checkpoint", default=None)
    ckpt.add_argument("--stage2_checkpoint", default=None)
    parser.add_argument(
        "--video", required=True,
        help="Video directory, or a single video file",
    )
    parser.add_argument(
        "--num", type=int, default=5,
        help="How many videos to process when --video is a directory (default: 5)",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_frames", type=int, default=100)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--soft_frame", type=int, default=None,
        help="Frame for per-slot soft attention grid (default: auto)",
    )
    parser.add_argument(
        "--per_slot_files", action="store_true",
        help="Save soft_slots/slot_XX_soft_attention.png per slot",
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt_path = args.stage3_checkpoint or args.stage2_checkpoint
    model = load_vqa_model(args.config, ckpt_path, device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vids = find_videos(Path(args.video), args.num)
    logging.info(f"Will process {len(vids)} video(s) from {args.video}")

    all_summaries = []
    for vp in vids:
        logging.info(f"=== {vp.name} ===")
        try:
            all_summaries.append(
                process_video(
                    model, vp, out_dir, args.num_frames, args.image_size, device,
                    soft_frame=args.soft_frame,
                    per_slot_files=args.per_slot_files,
                )
            )
        except Exception as e:
            logging.warning(f"  failed: {e}")

    if all_summaries:
        with open(out_dir / "all_inventory.json", "w") as f:
            json.dump(all_summaries, f, indent=2)
    logging.info(f"Done → {out_dir}")


if __name__ == "__main__":
    main()