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
* Qualitative mask overlay: keep only high-attention connected regions for
  visible slots, then bilinearly upsample them to image size. This avoids
  paper figures that look like raw 27x27 patch mosaics.
* All figures saved as both .pdf (paper) and .png (preview).
"""

from __future__ import annotations

import sys
import textwrap
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from data.video_chatgpt_dataset import compute_scene_cut_mask, load_video  # noqa: E402
from scripts.visualize_stage3_inventory import load_vqa_model  # noqa: E402

# Paper categorical palette. The first eight colors are selected for strong
# contrast on video overlays; the remaining entries avoid immediate color reuse
# when an ActivityNet clip exposes more than eight persistent objects.
PALETTE = [
    "#2a78d6",  # blue
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
    "#e87ba4",  # magenta
    "#eb6834",  # orange
    "#6c757d",  # gray
    "#17a2b8",  # cyan
    "#8c564b",  # brown
    "#bcbd22",  # olive
    "#9467bd",  # purple
    "#2ca02c",  # green 2
    "#ff7f0e",  # orange 2
    "#1f77b4",  # blue 2
]

VIS_THR = 0.5
TEXT_DARK = "#202124"
TEXT_MUTED = "#5f6368"
OK_COLOR = "#137333"
BAD_COLOR = "#c5221f"

TYPE_NAMES = {0: "Motion", 1: "Spatial", 2: "Temporal", 3: "YesNo", 4: "Color",
              5: "Object", 6: "Location", 7: "Number", 8: "Other"}


def set_paper_style():
    """Consistent, compact Matplotlib style for ICLR-style paper figures."""
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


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


def _top_mass_mask(attn_map: np.ndarray, mass_fraction: float) -> np.ndarray:
    """Select the smallest high-attention patch set carrying mass_fraction."""
    flat = attn_map.reshape(-1)
    total = float(flat.sum())
    if total <= 0:
        return np.zeros_like(attn_map, dtype=bool)
    order = np.argsort(flat)[::-1]
    csum = np.cumsum(flat[order])
    keep_n = int(np.searchsorted(csum, total * mass_fraction, side="left") + 1)
    keep = np.zeros(flat.shape[0], dtype=bool)
    keep[order[:keep_n]] = True
    return keep.reshape(attn_map.shape)


def _connected_components(mask: np.ndarray) -> List[List[Tuple[int, int]]]:
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps: List[List[Tuple[int, int]]] = []
    for y in range(H):
        for x in range(W):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            comp: List[Tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                comp.append((cy, cx))
                for ny in (cy - 1, cy, cy + 1):
                    for nx in (cx - 1, cx, cx + 1):
                        if ny == cy and nx == cx:
                            continue
                        if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            comps.append(comp)
    return comps


def _clean_mask(mask: np.ndarray, min_area: int = 4, keep_largest: int = 2,
                dilate: int = 1) -> np.ndarray:
    comps = [c for c in _connected_components(mask) if len(c) >= min_area]
    comps.sort(key=len, reverse=True)
    out = np.zeros_like(mask, dtype=bool)
    for comp in comps[:keep_largest]:
        for y, x in comp:
            out[y, x] = True
    for _ in range(dilate):
        padded = np.pad(out, 1, constant_values=False)
        grown = np.zeros_like(out, dtype=bool)
        for dy in range(3):
            for dx in range(3):
                grown |= padded[dy:dy + out.shape[0], dx:dx + out.shape[1]]
        out = grown
    return out


def clean_instance_grid(attn_norm: np.ndarray, iid: np.ndarray, p_vis: np.ndarray,
                        thr: float = VIS_THR, mass_fraction: float = 0.72,
                        min_area: int = 4, keep_largest: int = 2,
                        dilate: int = 1) -> np.ndarray:
    """Sparse, filtered instance masks for paper figures.

    Unlike instance_id_grid, this does not force every patch to pick an object.
    It keeps only high-attention connected regions for visible slots, which is
    much closer to what readers expect from a qualitative object mask.
    """
    T, K, N = attn_norm.shape
    side = int(round(np.sqrt(N)))
    grids = np.full((T, side, side), -1, dtype=np.int64)
    scores = np.zeros((T, side, side), dtype=np.float32)
    for t in range(T):
        for k in range(K):
            uid = int(iid[t, k])
            if uid < 0 or p_vis[t, k] <= thr:
                continue
            amap = attn_norm[t, k].reshape(side, side)
            mask = _clean_mask(
                _top_mass_mask(amap, mass_fraction),
                min_area=min_area,
                keep_largest=keep_largest,
                dilate=dilate,
            )
            update = mask & (amap > scores[t])
            grids[t, update] = uid
            scores[t, update] = amap[update]
    return grids


def clean_slot_grid_for_instance(attn_norm: np.ndarray, iid: np.ndarray,
                                 p_vis: np.ndarray, uid: int,
                                 thr: float = VIS_THR,
                                 mass_fraction: float = 0.72,
                                 min_area: int = 4,
                                 keep_largest: int = 2,
                                 dilate: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-frame masks for one instance, colored by raw slot index."""
    T, K, N = attn_norm.shape
    side = int(round(np.sqrt(N)))
    grids = np.full((T, side, side), -1, dtype=np.int64)
    slot_ids = np.full(T, -1, dtype=np.int64)
    for t in range(T):
        candidates = np.where((iid[t] == uid) & (p_vis[t] > thr))[0]
        if len(candidates) == 0:
            continue
        k = int(candidates[np.argmax(p_vis[t, candidates])])
        slot_ids[t] = k
        amap = attn_norm[t, k].reshape(side, side)
        mask = _clean_mask(
            _top_mass_mask(amap, mass_fraction),
            min_area=min_area,
            keep_largest=keep_largest,
            dilate=dilate,
        )
        grids[t, mask] = k
    return grids, slot_ids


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


def overlay_smooth(frame_u8: np.ndarray, id_map: np.ndarray,
                   colors: Dict[int, np.ndarray], alpha: float = 0.45,
                   only_ids: Optional[Sequence[int]] = None) -> np.ndarray:
    """Alpha-blend low-res masks with bilinear upsampling, avoiding patch blocks."""
    H, W, _ = frame_u8.shape
    out = frame_u8.astype(np.float32).copy()
    ids = [int(v) for v in np.unique(id_map) if v >= 0]
    for v in ids:
        if v not in colors:
            continue
        if only_ids is not None and v not in only_ids:
            continue
        mask = (id_map == v).astype(np.float32)
        if mask.max() <= 0:
            continue
        resample = getattr(Image, "Resampling", Image).BILINEAR
        up = np.asarray(Image.fromarray(mask).resize((W, H), resample),
                        dtype=np.float32)
        up = np.clip(up, 0.0, 1.0)[..., None]
        a = alpha * up
        out = out * (1.0 - a) + colors[v] * a
    return out.clip(0, 255).astype(np.uint8)


def tone_map(frame_u8: np.ndarray, low: float = 1.0, high: float = 99.0,
             gamma: float = 0.96, contrast: float = 1.04) -> np.ndarray:
    """Lightweight display-only normalization for qualitative video panels."""
    arr = frame_u8.astype(np.float32)
    lo = np.percentile(arr, low)
    hi = np.percentile(arr, high)
    if hi > lo:
        arr = (arr - lo) * (255.0 / (hi - lo))
    arr = np.clip(arr, 0.0, 255.0) / 255.0
    arr = np.power(arr, gamma) * 255.0
    arr = (arr - 127.5) * contrast + 127.5
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def attention_overlay(frame_u8: np.ndarray, attn_map: np.ndarray,
                      color: np.ndarray, alpha: float = 0.92,
                      gamma: float = 0.72) -> np.ndarray:
    """Render one soft slot-attention map in the SlotVLM-style grid.

    The frame is converted to a dim grayscale background; the slot attention is
    bilinearly upsampled and contrast-normalized before adding a single color.
    """
    H, W, _ = frame_u8.shape
    side = int(round(np.sqrt(attn_map.size)))
    mask = attn_map.reshape(side, side).astype(np.float32)
    lo, hi = np.percentile(mask, [3, 99.5])
    if hi <= lo:
        hi = float(mask.max())
        lo = float(mask.min())
    if hi <= lo:
        norm = np.zeros_like(mask, dtype=np.float32)
    else:
        norm = np.clip((mask - lo) / (hi - lo), 0.0, 1.0)
    norm = norm ** gamma
    resample = getattr(Image, "Resampling", Image).BILINEAR
    up = np.asarray(Image.fromarray(norm).resize((W, H), resample),
                    dtype=np.float32)
    up = np.clip(up, 0.0, 1.0)[..., None]

    gray = (0.299 * frame_u8[..., 0] + 0.587 * frame_u8[..., 1] +
            0.114 * frame_u8[..., 2]).astype(np.float32)
    base = np.repeat(gray[..., None], 3, axis=2) * 0.42 + 18.0
    out = base * (1.0 - alpha * up) + color * (alpha * up)
    return out.clip(0, 255).astype(np.uint8)


def clean_attention_overlay(frame_u8: np.ndarray, attn_map: np.ndarray,
                            color: np.ndarray, alpha: float = 0.72,
                            mass_fraction: float = 0.70,
                            min_area: int = 4,
                            keep_largest: int = 2,
                            dilate: int = 1) -> np.ndarray:
    """Render a paper-friendly high-attention slot region.

    This drops diffuse low-confidence response and keeps only the largest
    connected high-mass regions, which reads as an object mask instead of a
    noisy patch heatmap.
    """
    H, W, _ = frame_u8.shape
    side = int(round(np.sqrt(attn_map.size)))
    amap = attn_map.reshape(side, side).astype(np.float32)
    mask = _clean_mask(
        _top_mass_mask(amap, mass_fraction),
        min_area=min_area,
        keep_largest=keep_largest,
        dilate=dilate,
    ).astype(np.float32)
    resample = getattr(Image, "Resampling", Image).BILINEAR
    up = np.asarray(Image.fromarray(mask).resize((W, H), resample),
                    dtype=np.float32)
    up = np.clip(up, 0.0, 1.0)[..., None]

    gray = (0.299 * frame_u8[..., 0] + 0.587 * frame_u8[..., 1] +
            0.114 * frame_u8[..., 2]).astype(np.float32)
    base = np.repeat(gray[..., None], 3, axis=2) * 0.52 + 28.0
    out = base * (1.0 - alpha * up) + color * (alpha * up)
    return out.clip(0, 255).astype(np.uint8)


def pick_uniform(T: int, n: int) -> List[int]:
    return [int(round(x)) for x in np.linspace(0, T - 1, n)]


def pick_interior(T: int, n: int, margin: float = 0.08) -> List[int]:
    """Uniform sample that avoids very first/last frames (often title/black)."""
    if T <= 1:
        return [0] * n
    lo = margin * (T - 1)
    hi = (1.0 - margin) * (T - 1)
    return [int(round(x)) for x in np.linspace(lo, hi, n)]


def time_label(t: int, T: int) -> str:
    if T <= 1:
        return "0%"
    return f"{int(round(100 * t / (T - 1)))}%"


def panel_label(ax, label: str, x: float = 0.02, y: float = 0.96):
    ax.text(
        x, y, label, transform=ax.transAxes, ha="left", va="top",
        fontsize=8.5, fontweight="bold", color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                  edgecolor="none", alpha=0.82),
    )


def wrap_line(text: str, width: int = 48, max_chars: Optional[int] = None) -> str:
    text = " ".join(str(text).split())
    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars - 1].rstrip() + "..."
    return textwrap.fill(text, width=width)


def savefig(fig, out_stem: str):
    Path(out_stem).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem + ".pdf", bbox_inches="tight", pad_inches=0.035, dpi=300)
    fig.savefig(out_stem + ".png", bbox_inches="tight", pad_inches=0.035, dpi=220)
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
