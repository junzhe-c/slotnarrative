"""Shared utilities for the paper figures.

Everything here reuses the existing pipeline verbatim:
  * model loading  -> scripts.visualize_stage3_inventory.load_vqa_model
  * video loading  -> data.video_chatgpt_dataset.load_video / compute_scene_cut_mask
  * encoding       -> model.encode_video (frozen stack; returns attention_slot,
                      object_index_map, p_visible_seq, ...)

Conventions
-----------
* Instance colors: fixed CVD-safe categorical palette, assigned by order of first
  appearance in the clip (NOT by raw id value), so colors are stable within a
  figure and never cycled mid-figure.
* Segmentation overlay: per patch n take k* = argmax_k attention_slot[t,:,n]
  (slot-competitive, sum_k=1), map to instance id via object_index_map[t,k*],
  masked by p_visible > thr. 27x27 -> image size by nearest-neighbor upsample.
* All figures saved as both .pdf (paper) and .png (preview).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data.video_chatgpt_dataset import compute_scene_cut_mask, load_video  # noqa: E402
from scripts.visualize_stage3_inventory import load_vqa_model  # noqa: E402

# CVD-safe categorical palette (fixed order, never cycled by rank).
PALETTE = [
    "#2a78d6",  # blue
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
    "#e87ba4",  # magenta
    "#eb6834",  # orange
]

VIS_THR = 0.5

TYPE_NAMES = {0: "Motion", 1: "Spatial", 2: "Temporal", 3: "YesNo", 4: "Color",
              5: "Object", 6: "Location", 7: "Number", 8: "Other"}


def hex2rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def load_model(config: str, checkpoint: str, device: torch.device):
    model = load_vqa_model(config, checkpoint, device)
    model.eval()
    return model


def load_frames(video_path: str, num_frames: int = 100, image_size: int = 384,
                device: Optional[torch.device] = None):
    """Returns (frames_u8 (T,H,W,3), frames_tensor (1,T,3,H,W) normalized,
    scene_cut (1,T-1) bool tensor)."""
    frames_u8 = load_video(str(video_path), num_frames=num_frames, image_size=image_size)
    cut_np, _ = compute_scene_cut_mask(
        frames_u8, enabled=True, method="hsv_bhattacharyya",
        threshold=0.35, h_bins=50, s_bins=60)
    cut = torch.from_numpy(cut_np).bool().unsqueeze(0)
    x = torch.from_numpy(frames_u8).float().permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    x = ((x - mean) / std).unsqueeze(0)
    if device is not None:
        x, cut = x.to(device), cut.to(device)
    return frames_u8, x, cut


@torch.no_grad()
def encode(model, frames_tensor: torch.Tensor, scene_cut: torch.Tensor) -> Dict[str, np.ndarray]:
    enc = model.encode_video(frames_tensor, scene_cut_mask=scene_cut)
    out = {
        "attn_slot": enc["attention_slot"][0].float().cpu().numpy(),        # (T,K,N) sum_k=1
        "attn_norm": enc["attention_normalized"][0].float().cpu().numpy(),  # (T,K,N) sum_n=1
        "iid": enc["object_index_map"][0].long().cpu().numpy(),             # (T,K)
        "p_vis": enc["p_visible_seq"][0].float().cpu().numpy(),             # (T,K)
    }
    if enc.get("reid_events") is not None:
        out["reid"] = enc["reid_events"][0].float().cpu().numpy()           # (T,K)
    return out


def instance_id_grid(attn_slot: np.ndarray, iid: np.ndarray, p_vis: np.ndarray,
                     thr: float = VIS_THR) -> np.ndarray:
    """(T,K,N)+(T,K) -> (T,side,side) int map of instance ids (-1 = background)."""
    T, K, N = attn_slot.shape
    side = int(round(np.sqrt(N)))
    kstar = attn_slot.argmax(axis=1)                                   # (T,N)
    grid = np.full((T, N), -1, dtype=np.int64)
    for t in range(T):
        ids_t = iid[t]                                                 # (K,)
        vis_t = p_vis[t] > thr
        g = ids_t[kstar[t]]
        g[~vis_t[kstar[t]]] = -1
        grid[t] = g
    return grid.reshape(T, side, side)


def slot_index_grid(attn_slot: np.ndarray) -> np.ndarray:
    """(T,K,N) -> (T,side,side) argmax slot index (the w/o-memory identity)."""
    T, K, N = attn_slot.shape
    side = int(round(np.sqrt(N)))
    return attn_slot.argmax(axis=1).reshape(T, side, side)


def color_map_for_ids(id_grids: np.ndarray) -> Dict[int, np.ndarray]:
    """Assign palette colors by order of FIRST APPEARANCE (stable within figure)."""
    order: List[int] = []
    for t in range(id_grids.shape[0]):
        for v in np.unique(id_grids[t]):
            if v >= 0 and v not in order:
                order.append(int(v))
    return {v: hex2rgb(PALETTE[i % len(PALETTE)]) for i, v in enumerate(order)}


def overlay(frame_u8: np.ndarray, id_map: np.ndarray,
            colors: Dict[int, np.ndarray], alpha: float = 0.45,
            only_ids: Optional[Sequence[int]] = None) -> np.ndarray:
    """Alpha-blend colored instance regions onto a frame (nearest upsample)."""
    H, W, _ = frame_u8.shape
    side = id_map.shape[0]
    up = np.repeat(np.repeat(id_map, H // side + 1, 0), W // side + 1, 1)[:H, :W]
    out = frame_u8.astype(np.float32).copy()
    for v, c in colors.items():
        if only_ids is not None and v not in only_ids:
            continue
        m = up == v
        out[m] = (1 - alpha) * out[m] + alpha * c
    return out.clip(0, 255).astype(np.uint8)


def pick_uniform(T: int, n: int) -> List[int]:
    return [int(round(x)) for x in np.linspace(0, T - 1, n)]


def savefig(fig, out_stem: str):
    Path(out_stem).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem + ".pdf", bbox_inches="tight", dpi=300)
    fig.savefig(out_stem + ".png", bbox_inches="tight", dpi=160)
    print(f"saved: {out_stem}.pdf / .png")


def style_axes_off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def read_jsonl(path: str) -> List[dict]:
    import json
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_video(video_dir: str, video_name: str) -> Optional[str]:
    """Resolve `{name}.mp4` or `v_{name}.mp4` (same rule as the Stage-3 loader)."""
    for stem in (video_name, f"v_{video_name}"):
        for ext in (".mp4", ".avi", ".mkv", ".webm"):
            p = Path(video_dir) / f"{stem}{ext}"
            if p.exists():
                return str(p)
    return None
