#!/usr/bin/env python3
"""
Probe: are Stage-1 slot vectors CONTENT codes or CHANNEL codes?

Channel-code hypothesis: slot vectors mainly encode "which slot index I am"
(an artifact of the SlotContrast shortcut solution), not "what object I hold".
If true, every downstream identity mechanism built on slot-vector cosine
(Stage-2 re-ID w_identity, Stage-3 identity prototypes) is operating on
near-zero content.

Two independent tests, run offline on a frozen checkpoint (no training):

TEST 1 — three cosine groups over visible (t,k) positions
    A. same slot k, different times      (channel code predicts ≈ 1)
    B. same instance id, different slots (channel code predicts ≈ 0)
    C. different instances               (baseline, ≈ 0)
  Verdict: A≈1 AND B≈C≈0  → channel code confirmed.
           B clearly > C  → slot vectors carry real object content.

TEST 2 — linear probe with a channel-code CONTROL
    Predict the attention-pooled SigLIP patch feature (true appearance,
    D_v=1152) from:
      X_slot   = the slot vector                  (content + channel info)
      X_onehot = the slot INDEX as a one-hot      (channel info ONLY)
    Ridge regression, closed form, train/test split BY VIDEO.
  Verdict: R²(slot) ≈ R²(onehot)  → slot vector adds no content beyond its
                                    channel id → channel code confirmed.
           R²(slot) ≫ R²(onehot)  → slot vector does encode appearance.

Usage:
    python scripts/probe_slot_content.py \
        --stage3_checkpoint outputs/stage3_vqa_withoutlora/checkpoints/epoch02.ckpt \
        --selection_file outputs/viz_by_type/selection.json \
        --output outputs/probe_slot_content.json

    # or sample videos from a directory instead of a selection file:
    python scripts/probe_slot_content.py \
        --stage3_checkpoint ... \
        --video_dir all_test --num_videos 12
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
MAX_PAIRS_PER_GROUP_PER_VIDEO = 2000


def _fmt_gap(b, c):
    if b is None or c is None:
        return "n/a"
    return f"{b - c:+.4f}"


# --------------------------------------------------------------------------- #
#  Encoding (matches train/eval: scene_cut passed)
# --------------------------------------------------------------------------- #

@torch.no_grad()
def encode_one(model, video_path: Path, num_frames: int, image_size: int, device):
    frames_raw = load_video(str(video_path), num_frames=num_frames, image_size=image_size)
    cut_np, _ = compute_scene_cut_mask(
        frames_raw, enabled=True, method="hsv_bhattacharyya",
        threshold=0.35, h_bins=50, s_bins=60,
    )
    scene_cut = torch.from_numpy(cut_np).bool().unsqueeze(0).to(device)

    frames = torch.from_numpy(frames_raw).float().permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    frames = ((frames - mean) / std).unsqueeze(0).to(device)

    enc = model.encode_video(frames, scene_cut_mask=scene_cut)

    slots = enc["slots_seq"][0].float().cpu()              # (T, K, D_s)
    p_vis = enc["p_visible_seq"][0].float().cpu()          # (T, K)
    iid = enc["object_index_map"][0].long().cpu()          # (T, K), -1 = none
    attn = enc["attention_normalized"][0].float()          # (T, K, N) sum_n = 1
    vfeat = enc["vision_features"][0].float()              # (T, N, D_v)

    # Attention-pooled SigLIP feature per (t, k): the TRUE appearance of
    # whatever this slot is looking at. attention_normalized already sums to 1
    # over patches, so this is a weighted mean.
    pooled = torch.einsum("tkn,tnd->tkd", attn, vfeat).cpu()  # (T, K, D_v)

    return slots, p_vis, iid, pooled


# --------------------------------------------------------------------------- #
#  TEST 1: three cosine groups
# --------------------------------------------------------------------------- #

def _sample_index_pairs(valid, iid, rng, T, K, max_pairs):
    """Sample (pos1, pos2) index pairs for groups A / B / C from the valid
    (visible & assigned) positions of one video. Pairs are sampled ONCE so the
    raw and mean-centered cosines are a PAIRED comparison on identical pairs."""
    by_slot = {k: [] for k in range(K)}
    by_inst = {}
    for t in range(T):
        for k in range(K):
            if valid[t, k]:
                by_slot[k].append(t)
                by_inst.setdefault(int(iid[t, k]), []).append((t, k))

    pairs_A, pairs_B, pairs_C = [], [], []

    # A: same slot, different times
    for k in range(K):
        ts = by_slot[k]
        if len(ts) < 2:
            continue
        n_pairs = min(len(ts), max_pairs // max(K, 1))
        for _ in range(n_pairs):
            t1, t2 = rng.sample(ts, 2)
            pairs_A.append(((t1, k), (t2, k)))

    # B: same instance, DIFFERENT slots
    for _u, pos in by_inst.items():
        for _ in range(min(len(pos) * 2, max_pairs)):
            (t1, k1), (t2, k2) = rng.sample(pos, 2) if len(pos) >= 2 else (pos[0], pos[0])
            if k1 != k2:
                pairs_B.append(((t1, k1), (t2, k2)))
    pairs_B = pairs_B[:max_pairs]

    # C: different instances, DIFFERENT slots (fair baseline for B — under a
    # channel code, same-slot pairs are ≈1 regardless of instance and would
    # pollute the baseline if allowed here)
    all_pos = [(t, k) for t in range(T) for k in range(K) if valid[t, k]]
    if len(all_pos) >= 2:
        tries = 0
        while len(pairs_C) < max_pairs and tries < max_pairs * 4:
            tries += 1
            (t1, k1), (t2, k2) = rng.sample(all_pos, 2)
            if k1 != k2 and int(iid[t1, k1]) != int(iid[t2, k2]):
                pairs_C.append(((t1, k1), (t2, k2)))
    return pairs_A, pairs_B, pairs_C


def _cos_on_pairs(sn, pairs):
    return [float(torch.dot(sn[a[0], a[1]], sn[b[0], b[1]])) for a, b in pairs]


def cosine_groups(slots, p_vis, iid, rng, vis_thr=VIS_THR,
                  max_pairs=MAX_PAIRS_PER_GROUP_PER_VIDEO):
    """Cosine groups A / B / C within one video, on BOTH raw slot vectors and
    per-video mean-centered vectors (paired on identical sampled pairs).

    Centering subtracts the mean of all valid slot vectors in the clip. The
    common direction shared by every slot (scene/background, positional
    collapse) inflates ALL pairwise cosines uniformly and can masquerade as a
    B−C gap (raw C can sit at 0.6+ when slots collapse toward one direction);
    removing it isolates the instance-discriminative content. The '_c' groups
    are the anisotropy-robust signal — read B−C_centered for go/no-go.

    All positions restricted to visible (p_vis > thr) AND assigned (iid >= 0).
    """
    T, K, _ = slots.shape
    valid = (p_vis > vis_thr) & (iid >= 0)                  # (T, K)

    sn_raw = F.normalize(slots, dim=-1)
    if bool(valid.any()):
        mu = slots[valid].mean(dim=0)                       # (D,) per-video mean
    else:
        mu = torch.zeros(slots.shape[-1], dtype=slots.dtype)
    sn_cen = F.normalize(slots - mu, dim=-1)

    pA, pB, pC = _sample_index_pairs(valid, iid, rng, T, K, max_pairs)

    return {
        "A_same_slot": _cos_on_pairs(sn_raw, pA),
        "B_same_instance_cross_slot": _cos_on_pairs(sn_raw, pB),
        "C_diff_instance": _cos_on_pairs(sn_raw, pC),
        "A_c_same_slot": _cos_on_pairs(sn_cen, pA),
        "B_c_same_instance_cross_slot": _cos_on_pairs(sn_cen, pB),
        "C_c_diff_instance": _cos_on_pairs(sn_cen, pC),
    }


# --------------------------------------------------------------------------- #
#  TEST 2: ridge probe  slot-vector vs slot-index-onehot  →  pooled SigLIP
# --------------------------------------------------------------------------- #

def _ridge_r2(X_tr, Y_tr, X_te, Y_te, lam=1e-2):
    """Closed-form ridge; returns variance-weighted R² on the test split.

    Features and targets are standardized with TRAIN statistics so lam acts on
    a comparable scale regardless of input dimensionality / magnitude.
    """
    X_tr = np.asarray(X_tr, dtype=np.float64)
    Y_tr = np.asarray(Y_tr, dtype=np.float64)
    X_te = np.asarray(X_te, dtype=np.float64)
    Y_te = np.asarray(Y_te, dtype=np.float64)

    xm, ym = X_tr.mean(0), Y_tr.mean(0)
    xs = X_tr.std(0) + 1e-8
    Xc, Yc = (X_tr - xm) / xs, Y_tr - ym
    d = Xc.shape[1]
    n = Xc.shape[0]
    W = np.linalg.solve(Xc.T @ Xc + lam * n * np.eye(d), Xc.T @ Yc)

    pred = ((X_te - xm) / xs) @ W + ym
    ss_res = ((Y_te - pred) ** 2).sum()
    ss_tot = ((Y_te - Y_te.mean(0)) ** 2).sum()
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def linear_probe(per_video_samples, lam=1e-2, seed=0):
    """per_video_samples: list of dicts with 'slot_x', 'onehot_x', 'y' arrays.

    Train/test split BY VIDEO (held-out videos) so the probe must generalize
    across clips, not memorize per-clip statistics.
    """
    rng = random.Random(seed)
    n_vid = len(per_video_samples)
    if n_vid < 2:
        return {"error": "need >= 2 videos for a by-video split"}

    idx = list(range(n_vid))
    rng.shuffle(idx)
    n_te = max(1, n_vid // 3)
    te_idx, tr_idx = set(idx[:n_te]), set(idx[n_te:])

    def stack(key, which):
        return np.concatenate([per_video_samples[i][key] for i in which], axis=0)

    Xs_tr, Xs_te = stack("slot_x", tr_idx), stack("slot_x", te_idx)
    Xo_tr, Xo_te = stack("onehot_x", tr_idx), stack("onehot_x", te_idx)
    Y_tr, Y_te = stack("y", tr_idx), stack("y", te_idx)

    r2_slot = _ridge_r2(Xs_tr, Y_tr, Xs_te, Y_te, lam)
    r2_onehot = _ridge_r2(Xo_tr, Y_tr, Xo_te, Y_te, lam)
    # joint: does the slot vector add anything ON TOP of the channel id?
    Xj_tr = np.concatenate([Xs_tr, Xo_tr], axis=1)
    Xj_te = np.concatenate([Xs_te, Xo_te], axis=1)
    r2_joint = _ridge_r2(Xj_tr, Y_tr, Xj_te, Y_te, lam)

    return {
        "n_train_samples": int(Y_tr.shape[0]),
        "n_test_samples": int(Y_te.shape[0]),
        "n_train_videos": len(tr_idx),
        "n_test_videos": len(te_idx),
        "r2_slot_vector": r2_slot,
        "r2_slot_index_onehot": r2_onehot,
        "r2_joint": r2_joint,
        "content_gain_over_channel": r2_slot - r2_onehot,
    }


# --------------------------------------------------------------------------- #
#  Verdict
# --------------------------------------------------------------------------- #

def make_verdict(cosA, cosB, cosC, cosAc, cosBc, cosCc, probe):
    def _m(x):
        return float(np.mean(x)) if len(x) else float("nan")
    a, b, c = _m(cosA), _m(cosB), _m(cosC)
    ac, bc, cc = _m(cosAc), _m(cosBc), _m(cosCc)
    gain = probe.get("content_gain_over_channel", float("nan"))

    # Verdict uses the anisotropy-robust signals: CENTERED B−C (raw B−C is
    # inflated by a shared per-clip direction) and the probe's content gain
    # (R²slot − R²onehot, robust to global cosine inflation by construction).
    bc_gap = bc - cc
    cos_channel_code = (a > 0.9) and (abs(bc_gap) < 0.05)
    probe_channel_code = (not np.isnan(gain)) and (gain < 0.05)

    if cos_channel_code and probe_channel_code:
        verdict = "CHANNEL_CODE_CONFIRMED"
        note = ("Slot vectors behave as channel codes: centered same-instance-"
                "cross-slot is no more similar than random, and the slot vector "
                "predicts appearance no better than the slot index alone. "
                "Identity prototypes built on slot-vector cosine carry near-zero "
                "content.")
    elif (bc_gap > 0.15) and (gain > 0.15):
        verdict = "CONTENT_CODE"
        note = ("Slot vectors carry real object content: centered cross-slot "
                "same-instance similarity is clearly above random AND the slot "
                "vector predicts appearance well beyond the channel id.")
    else:
        verdict = "MIXED"
        note = ("Partial content signal. NOTE raw B−C is anisotropy-inflated; "
                "trust B_minus_C_centered and the R² gain. If centered B−C ≈ 0 "
                "while raw B−C > 0, the raw gap is a collapse/anisotropy "
                "artifact, not instance content.")

    return {
        "mean_cos_A_same_slot": a,
        "mean_cos_B_same_instance_cross_slot": b,
        "mean_cos_C_diff_instance": c,
        "B_minus_C": b - c,
        "mean_cos_A_centered": ac,
        "mean_cos_B_centered": bc,
        "mean_cos_C_centered": cc,
        "B_minus_C_centered": bc_gap,
        "probe": probe,
        "verdict": verdict,
        "note": note,
    }


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

def collect_video_paths(args):
    paths = []
    if args.selection_file and Path(args.selection_file).exists():
        sel = json.load(open(args.selection_file))
        # accept either {type: {video_path: ...}} or a list of dicts
        items = sel.values() if isinstance(sel, dict) else sel
        for it in items:
            vp = it.get("video_path") if isinstance(it, dict) else None
            if vp:
                paths.append(Path(vp))
    if args.video_dir:
        vids = sorted(Path(args.video_dir).glob("*.mp4"))
        rng = random.Random(args.seed)
        rng.shuffle(vids)
        paths.extend(vids[: args.num_videos])
    # dedupe, keep order
    seen, out = set(), []
    for p in paths:
        if str(p) not in seen:
            seen.add(str(p))
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--stage3_checkpoint", required=True)
    ap.add_argument("--selection_file", default="outputs/viz_by_type/selection.json")
    ap.add_argument("--video_dir", default=None)
    ap.add_argument("--num_videos", type=int, default=12)
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--max_probe_samples_per_video", type=int, default=400)
    ap.add_argument("--ridge_lambda", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--output", default="outputs/probe_slot_content.json")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_vqa_model(args.config, args.stage3_checkpoint, device)
    model.eval()

    video_paths = collect_video_paths(args)
    if len(video_paths) < 2:
        print("Need at least 2 videos (selection_file and/or video_dir).")
        sys.exit(1)
    print(f"Probing {len(video_paths)} videos...")

    all_A, all_B, all_C = [], [], []
    all_Ac, all_Bc, all_Cc = [], [], []
    probe_samples = []
    per_video = []

    for vp in video_paths:
        try:
            slots, p_vis, iid, pooled = encode_one(
                model, vp, args.num_frames, args.image_size, device)
        except Exception as e:  # noqa: BLE001
            print(f"  skip {vp.name}: {e}")
            continue

        T, K, _ = slots.shape
        groups = cosine_groups(slots, p_vis, iid, rng)
        all_A += groups["A_same_slot"]
        all_B += groups["B_same_instance_cross_slot"]
        all_C += groups["C_diff_instance"]
        all_Ac += groups["A_c_same_slot"]
        all_Bc += groups["B_c_same_instance_cross_slot"]
        all_Cc += groups["C_c_diff_instance"]

        # probe samples: visible & assigned positions only
        valid_pos = [(t, k) for t in range(T) for k in range(K)
                     if p_vis[t, k] > VIS_THR and iid[t, k] >= 0]
        rng.shuffle(valid_pos)
        valid_pos = valid_pos[: args.max_probe_samples_per_video]
        if valid_pos:
            sx = np.stack([slots[t, k].numpy() for t, k in valid_pos])
            oh = np.zeros((len(valid_pos), K), dtype=np.float32)
            for i, (_, k) in enumerate(valid_pos):
                oh[i, k] = 1.0
            y = np.stack([pooled[t, k].numpy() for t, k in valid_pos])
            probe_samples.append({"slot_x": sx, "onehot_x": oh, "y": y})

        vid_rec = {
            "video": vp.name,
            "n_A": len(groups["A_same_slot"]),
            "n_B": len(groups["B_same_instance_cross_slot"]),
            "n_C": len(groups["C_diff_instance"]),
            "mean_A": float(np.mean(groups["A_same_slot"])) if groups["A_same_slot"] else None,
            "mean_B": float(np.mean(groups["B_same_instance_cross_slot"])) if groups["B_same_instance_cross_slot"] else None,
            "mean_C": float(np.mean(groups["C_diff_instance"])) if groups["C_diff_instance"] else None,
            "mean_B_c": float(np.mean(groups["B_c_same_instance_cross_slot"])) if groups["B_c_same_instance_cross_slot"] else None,
            "mean_C_c": float(np.mean(groups["C_c_diff_instance"])) if groups["C_c_diff_instance"] else None,
        }
        per_video.append(vid_rec)
        print(f"  {vp.name}: B−C={_fmt_gap(vid_rec['mean_B'], vid_rec['mean_C'])} "
              f"B−C_cen={_fmt_gap(vid_rec['mean_B_c'], vid_rec['mean_C_c'])}")

    probe = linear_probe(probe_samples, lam=args.ridge_lambda, seed=args.seed)
    result = make_verdict(all_A, all_B, all_C, all_Ac, all_Bc, all_Cc, probe)
    result["per_video"] = per_video
    result["n_videos"] = len(per_video)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    print("\n=== COSINE GROUPS (raw) ===")
    print(f"  A same-slot diff-time      : {result['mean_cos_A_same_slot']:.4f}")
    print(f"  B same-instance cross-slot : {result['mean_cos_B_same_instance_cross_slot']:.4f}")
    print(f"  C diff-instance            : {result['mean_cos_C_diff_instance']:.4f}")
    print(f"  B - C (raw, anisotropy-inflated) : {result['B_minus_C']:.4f}")
    print("=== COSINE GROUPS (per-clip mean-centered — anisotropy-robust) ===")
    print(f"  B same-instance cross-slot : {result['mean_cos_B_centered']:.4f}")
    print(f"  C diff-instance            : {result['mean_cos_C_centered']:.4f}")
    print(f"  B - C (centered) ***go/no-go*** : {result['B_minus_C_centered']:.4f}")
    print("=== LINEAR PROBE (predict pooled SigLIP appearance) ===")
    print(f"  R² slot vector             : {probe.get('r2_slot_vector'):.4f}")
    print(f"  R² slot-index one-hot      : {probe.get('r2_slot_index_onehot'):.4f}")
    print(f"  content gain over channel  : {probe.get('content_gain_over_channel'):.4f}")
    print(f"\nVERDICT: {result['verdict']}")
    print(result["note"])
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()