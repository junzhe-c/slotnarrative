#!/usr/bin/env python3
"""
Visual manual review for suspicious re-ID cases:
  1. High slot appearance cos but oid swapped on reappear (cross-slot memory match)
  2. Concurrent same-oid frames: do co-visible slots attend different regions?

Usage:
    python scripts/visualize_reid_suspicious_cases.py \\
        --audit_file outputs/reid_deep_audit.json \\
        --output_dir outputs/reid_manual_review
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

_ROOT = Path(__file__).parent.parent
_SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_SCRIPTS))

from data.video_chatgpt_dataset import compute_scene_cut_mask, load_video
from visualize_stage1 import SLOT_COLORS, _load_stage2_module, _normalize_video


def _attention_to_heatmap(attn_2d: np.ndarray, target_h: int, target_w: int):
    img = Image.fromarray(
        (attn_2d * 255 / max(attn_2d.max(), 1e-6)).astype(np.uint8)
    )
    img = img.resize((target_w, target_h), Image.BILINEAR)
    return np.asarray(img).astype(np.float32) / 255.0


def _forward_stage2(module, frames_norm, scene_cut, device):
    with torch.no_grad():
        enc = module.model(
            frames_norm, return_features=True, return_reconstruction=False,
            scene_cut_mask=scene_cut,
        )
        attn = enc.get("attention_normalized", enc["attention"]).detach()
        vf = enc.get("vision_features")
        vf = vf.detach() if vf is not None else None
        slots = enc["slots"].detach()
        obs = module.obs_extractor(
            attn, vf, attention_slot_normalized=enc["attention"].detach(),
        )
        traj = module.trajectory_encoder(obs)
        cent = module.obs_extractor.get_centroids(obs)
        po = module.presence_estimator(
            slots, module.obs_extractor.get_spatial_stats(obs).detach(),
        )
        mem = module.memory(
            states=traj, slots=slots, p_visible=po["p_visible"], centroids=cent,
            p_exist=po.get("p_exist"), observations=obs, attention=attn,
            vision_features=vf, scene_cut_mask=scene_cut,
        )
    return {
        "attn": attn[0].cpu().numpy(),
        "cent": cent[0].cpu().numpy(),
        "obj": mem["instance_id_map"][0].cpu().numpy(),
        "p_vis": po["p_visible"][0].cpu().numpy(),
        "reid": mem["reid_events"][0].cpu().numpy(),
    }


def plot_two_slot_compare(
    frame: np.ndarray,
    attn_t: np.ndarray,
    cent_t: np.ndarray,
    slot_a: int,
    slot_b: int,
    uid: int,
    t: int,
    Hp: int,
    Wp: int,
    save_path: Path,
    title_extra: str = "",
):
    """Side-by-side + overlay for two slots on the same frame."""
    H, W = frame.shape[:2]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    for ax, k, label in zip(
        axes[:2],
        [slot_a, slot_b],
        [f"slot {slot_a}", f"slot {slot_b}"],
    ):
        heat = _attention_to_heatmap(attn_t[k].reshape(Hp, Wp), H, W)
        ax.imshow(frame)
        ax.imshow(heat, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
        cx, cy = cent_t[k]
        ax.plot(cx * W, cy * H, "c+", markersize=14, markeredgewidth=2)
        ax.set_title(f"{label}  centroid=({cx:.2f},{cy:.2f})")
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[2]
    ax.imshow(frame)
    for k in [slot_a, slot_b]:
        heat = _attention_to_heatmap(attn_t[k].reshape(Hp, Wp), H, W)
        color = np.array(plt.matplotlib.colors.to_rgb(SLOT_COLORS[k % len(SLOT_COLORS)]))
        rgb = np.zeros((H, W, 3), dtype=np.float32)
        for c in range(3):
            rgb[:, :, c] = heat * color[c]
        ax.imshow(rgb, alpha=0.45)
        cx, cy = cent_t[k]
        ax.plot(cx * W, cy * H, "+", color=SLOT_COLORS[k % len(SLOT_COLORS)],
                markersize=14, markeredgewidth=2, label=f"slot {k}")
    dist = float(np.linalg.norm(cent_t[slot_a] - cent_t[slot_b]))
    ax.set_title(f"overlay  dist={dist:.3f}")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])

    fig.suptitle(
        f"t={t}  uid={uid}  slots=[{slot_a},{slot_b}]{title_extra}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_reid_swap_context(
    frames: np.ndarray,
    attn: np.ndarray,
    cent: np.ndarray,
    obj: np.ndarray,
    case: dict,
    Hp: int,
    Wp: int,
    save_path: Path,
):
    """Reappear frame + last-visible-before-gap frame for suspicious oid swap."""
    t = case["t"]
    k = case["k"]
    gap = case.get("gap_len") or 1
    t_prev = max(0, t - gap)
    H, W = frames.shape[1:3]

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for row, (ti, tag) in enumerate([(t_prev, f"last visible ~t={t_prev}"), (t, f"reappear t={t}")]):
        frame = frames[ti]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        for col, (title, show_uid) in enumerate([
            (f"{tag} slot {k}", False),
            (f"{tag} uid={case['uid']} prev={case['prev_uid_same_slot']}", True),
        ]):
            ax = axes[row, col]
            ax.imshow(frame)
            heat = _attention_to_heatmap(attn[ti, k].reshape(Hp, Wp), H, W)
            ax.imshow(heat, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
            cx, cy = cent[ti, k]
            ax.plot(cx * W, cy * H, "c+", markersize=12, markeredgewidth=2)
            uid_now = int(obj[ti, k]) if obj[ti, k] >= 0 else -1
            extra = f"  uid={uid_now}" if show_uid else ""
            ax.set_title(title + extra, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        f"SUSPICIOUS re-ID swap  {case.get('video_name','')}  "
        f"slot={k}  {case['prev_uid_same_slot']}→{case['uid']}  "
        f"slot_cos={case.get('slot_cos_with_prev_visible', 0):.3f}  "
        f"reid_score={case.get('reid_score', 0):.3f}",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _video_path(video_dir: Path, video_name: str) -> Path:
    stem = video_name if video_name.startswith("v_") else f"v_{video_name}"
    vp = video_dir / f"{stem}.mp4"
    if vp.exists():
        return vp
    return video_dir / video_name


def collect_suspicious_cases_from_forward(
    module, audit_records, video_dir, device, num_frames, image_size, cos_thr=0.85,
):
    """Full scan: cross-slot oid swaps with high self slot appearance."""
    out = []
    vis_thr = 0.5
    Hp = Wp = int(image_size // 14)

    with torch.no_grad():
        for rec in audit_records:
            vname = rec["video"]
            vp = _video_path(Path(video_dir), vname)
            frames_raw = load_video(str(vp), num_frames, image_size)
            cut_np, _ = compute_scene_cut_mask(
                frames_raw, True, "hsv_bhattacharyya", 0.35, 50, 60,
            )
            T = frames_raw.shape[0]
            scene_cut = torch.from_numpy(cut_np).bool().unsqueeze(0).to(device)
            frames_norm = _normalize_video(frames_raw).to(device)
            enc = module.model(
                frames_norm, return_features=True, return_reconstruction=False,
                scene_cut_mask=scene_cut,
            )
            attn = enc.get("attention_normalized", enc["attention"]).detach()
            vf = enc.get("vision_features")
            vf = vf.detach() if vf is not None else None
            slots = enc["slots"].detach()
            obs = module.obs_extractor(
                attn, vf, attention_slot_normalized=enc["attention"].detach(),
            )
            traj = module.trajectory_encoder(obs)
            cent = module.obs_extractor.get_centroids(obs)
            po = module.presence_estimator(
                slots, module.obs_extractor.get_spatial_stats(obs).detach(),
            )
            mem = module.memory(
                traj, slots, po["p_visible"], cent, po.get("p_exist"), obs, attn, vf,
                scene_cut,
            )
            obj = mem["instance_id_map"][0].cpu().numpy()
            reid = mem["reid_events"][0].cpu().numpy()
            p_vis = po["p_visible"][0].cpu().numpy()
            slots_np = slots[0].cpu().numpy()
            K = obj.shape[1]

            last_uid_gap = [-1] * K
            last_t_vis = [-1] * K
            last_slot_vec = [None] * K

            for k in range(K):
                for t in range(T):
                    vis = p_vis[t, k] > vis_thr
                    if vis and int(obj[t, k]) >= 0:
                        if t > 0 and not (p_vis[t - 1, k] > vis_thr) and reid[t, k] > 0.5:
                            prev_uid = last_uid_gap[k]
                            uid = int(obj[t, k])
                            if prev_uid >= 0 and uid != prev_uid and last_slot_vec[k] is not None:
                                a = last_slot_vec[k] / (np.linalg.norm(last_slot_vec[k]) + 1e-8)
                                b = slots_np[t, k] / (np.linalg.norm(slots_np[t, k]) + 1e-8)
                                cos = float(np.dot(a, b))
                                if cos >= cos_thr:
                                    out.append({
                                        "video_name": vname,
                                        "type_name": rec.get("type_name", ""),
                                        "t": t, "k": k, "uid": uid,
                                        "prev_uid_same_slot": prev_uid,
                                        "slot_cos_with_prev_visible": cos,
                                        "reid_score": float(mem["reid_scores"][0, t, k].item()),
                                        "gap_len": (t - last_t_vis[k]) if last_t_vis[k] >= 0 else None,
                                    })
                        last_uid_gap[k] = int(obj[t, k])
                        last_t_vis[k] = t
                        last_slot_vec[k] = slots_np[t, k].copy()
                    elif t > 0 and (p_vis[t - 1, k] > vis_thr) and not vis:
                        u = int(obj[t - 1, k])
                        if u >= 0:
                            last_uid_gap[k] = u
    return out


def collect_concurrent_reviews(audit_records, dist_thr=0.3):
    """Concurrent same-oid slot pairs, prioritizing far-apart centroids."""
    out = []
    for rec in audit_records:
        vname = rec["video"]
        for c in rec.get("sample_concurrent", []):
            out.append({
                "video_name": vname,
                "type_name": rec.get("type_name", ""),
                "t": c["t"],
                "uid": c["uid"],
                "slots": c["slots"],
                "dist_thr": dist_thr,
            })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit_file", default="outputs/reid_deep_audit.json")
    ap.add_argument("--checkpoint", default="outputs/stage2_real/checkpoints/best.ckpt")
    ap.add_argument("--config", default="configs/stage2_real_video.yaml")
    ap.add_argument("--video_dir", default="all_test")
    ap.add_argument("--output_dir", default="outputs/reid_manual_review")
    ap.add_argument("--cos_threshold", type=float, default=0.85)
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    audit = json.load(open(args.audit_file))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    module, _ = _load_stage2_module(args.config, args.checkpoint, device)
    suspicious = collect_suspicious_cases_from_forward(
        module, audit, args.video_dir, device, args.num_frames, args.image_size,
        args.cos_threshold,
    )
    concurrent = collect_concurrent_reviews(audit)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    Hp = Wp = int(args.image_size // 14)  # SigLIP patch grid

    manifest = {"suspicious_swaps": [], "concurrent_same_oid": []}

    # --- 1. Suspicious high-cos oid swaps ---
    print(f"=== Suspicious swaps (slot_cos >= {args.cos_threshold}): {len(suspicious)} ===")
    for i, case in enumerate(suspicious):
        vp = _video_path(Path(args.video_dir), case["video_name"])
        vname = case["video_name"].replace("v_", "")
        frames_raw = load_video(str(vp), args.num_frames, args.image_size)
        cut_np, _ = compute_scene_cut_mask(
            frames_raw, True, "hsv_bhattacharyya", 0.35, 50, 60,
        )
        scene_cut = torch.from_numpy(cut_np).bool().unsqueeze(0).to(device)
        frames_norm = _normalize_video(frames_raw).to(device)
        data = _forward_stage2(module, frames_norm, scene_cut, device)

        sub = out_dir / "suspicious_swap" / f"{i+1:02d}_{case['type_name']}_{vname}_t{case['t']}_k{case['k']}"
        sub.mkdir(parents=True, exist_ok=True)
        png = sub / "reid_swap_context.png"
        plot_reid_swap_context(
            frames_raw, data["attn"], data["cent"], data["obj"], case, Hp, Wp, png,
        )
        entry = {
            "idx": i + 1,
            "video": case["video_name"],
            "type": case.get("type_name"),
            "t": case["t"],
            "slot": case["k"],
            "prev_uid": case["prev_uid_same_slot"],
            "new_uid": case["uid"],
            "slot_cos": case.get("slot_cos_with_prev_visible"),
            "reid_score": case.get("reid_score"),
            "png": str(png),
        }
        manifest["suspicious_swaps"].append(entry)
        print(f"  [{i+1}] {case['type_name']} {vname} t={case['t']} slot={case['k']} "
              f"{case['prev_uid_same_slot']}→{case['uid']} cos={entry['slot_cos']:.3f}")

    # --- 2. Concurrent same-oid attention compare ---
    print(f"\n=== Concurrent same-oid frames to review: {len(concurrent)} ===")
    cache = {}
    for j, c in enumerate(concurrent):
        vp = _video_path(Path(args.video_dir), c["video_name"])
        vname = c["video_name"].replace("v_", "")
        if vname not in cache:
            frames_raw = load_video(str(vp), args.num_frames, args.image_size)
            cut_np, _ = compute_scene_cut_mask(
                frames_raw, True, "hsv_bhattacharyya", 0.35, 50, 60,
            )
            scene_cut = torch.from_numpy(cut_np).bool().unsqueeze(0).to(device)
            frames_norm = _normalize_video(frames_raw).to(device)
            cache[vname] = (frames_raw, _forward_stage2(module, frames_norm, scene_cut, device))

        frames_raw, data = cache[vname]
        t = c["t"]
        slots = c["slots"]
        if len(slots) < 2:
            continue
        # pick farthest pair
        best_pair, best_d = None, -1.0
        for a in range(len(slots)):
            for b in range(a + 1, len(slots)):
                d = float(np.linalg.norm(data["cent"][t, slots[a]] - data["cent"][t, slots[b]]))
                if d > best_d:
                    best_d, best_pair = d, (slots[a], slots[b])

        sa, sb = best_pair
        frame = frames_raw[t]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        sub = out_dir / "concurrent_same_oid" / (
            f"{j+1:02d}_{c['type_name']}_{vname}_t{t}_uid{c['uid']}_s{sa}s{sb}"
        )
        sub.mkdir(parents=True, exist_ok=True)
        png = sub / "two_slot_compare.png"
        verdict = "LIKELY_MERGE_ERROR" if best_d > c["dist_thr"] else "NEARBY_OK"
        plot_two_slot_compare(
            frame, data["attn"][t], data["cent"][t], sa, sb, c["uid"], t, Hp, Wp, png,
            title_extra=f"  dist={best_d:.3f}  [{verdict}]",
        )
        manifest["concurrent_same_oid"].append({
            "idx": j + 1,
            "video": c["video_name"],
            "type": c.get("type_name"),
            "t": t,
            "uid": c["uid"],
            "slots": slots,
            "pair_compared": [int(sa), int(sb)],
            "centroid_dist": best_d,
            "auto_verdict": verdict,
            "png": str(png),
        })
        print(f"  [{j+1}] {c['type_name']} {vname} t={t} uid={c['uid']} "
              f"slots={slots} pair=({sa},{sb}) dist={best_d:.3f} {verdict}")

    summary_path = out_dir / "manifest.json"
    with open(summary_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # human-readable summary
    lines = ["# Re-ID Manual Review Summary\n"]
    lines.append(f"## Suspicious oid swaps (slot_cos >= {args.cos_threshold}): {len(suspicious)}\n")
    for e in manifest["suspicious_swaps"]:
        lines.append(
            f"- **{e['idx']}** [{e['type']}] `{e['video']}` t={e['t']} slot={e['slot']}: "
            f"uid {e['prev_uid']}→{e['new_uid']}, cos={e['slot_cos']:.3f}, "
            f"score={e['reid_score']:.3f} → `{e['png']}`\n"
        )
    lines.append("\n## Concurrent same-oid (sample frames)\n")
    for e in manifest["concurrent_same_oid"]:
        lines.append(
            f"- **{e['idx']}** [{e['type']}] `{e['video']}` t={e['t']} uid={e['uid']} "
            f"pair={e['pair_compared']} dist={e['centroid_dist']:.3f} "
            f"**{e['auto_verdict']}** → `{e['png']}`\n"
        )
    (out_dir / "REVIEW.md").write_text("".join(lines))
    print(f"\nSaved manifest: {summary_path}")
    print(f"Saved review:   {out_dir / 'REVIEW.md'}")


if __name__ == "__main__":
    main()
