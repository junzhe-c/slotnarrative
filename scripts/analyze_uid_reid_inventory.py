#!/usr/bin/env python3
"""
Validate Stage-3 uid / re-ID / inventory (excluding SA architecture quality).

Metrics:
  1. UID accuracy
     - uid stability under continuous visibility (no scene cut)
     - uid mints on still_visible (should be rare; only scene-cut appearance break)
     - U/K inflation
  2. Re-ID effectiveness
     - reid vs new_object event counts on reappear frames
     - disappear→reappear uid consistency when reid_event fires
     - disappear→reappear uid consistency when new_object_event fires
  3. Inventory slot quality (features stored per uid)
     - visibility coverage per uid
     - slot-vector coherence (cosine first↔last frame for same uid)
     - spatial focus of attention at first activation (mass_concentration)

Usage:
    python scripts/analyze_uid_reid_inventory.py \\
        --selection_file outputs/viz_by_type/selection.json \\
        --stage3_checkpoint outputs/stage3_vqa_withoutlora/checkpoints/epoch02.ckpt
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from data.video_chatgpt_dataset import compute_scene_cut_mask, load_video
from scripts.visualize_anet_types_inventory import load_type_selection, load_vqa_model
from scripts.visualize_stage1_slot_grid import compute_slot_fragmentation


def _encode(model, video_path: Path, num_frames: int, image_size: int, device):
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
    return enc, frames_raw, scene_cut[0].cpu().numpy()


def analyze_uid(obj_map, p_vis, scene_cut, vis_thr=0.5):
    """UID assignment sanity (object_index_map only)."""
    T, K = obj_map.shape
    sc = np.zeros(T, dtype=bool)
    if scene_cut is not None and len(scene_cut) == T - 1:
        sc[1:] = scene_cut

    still_vis_uid_changes = 0
    still_vis_frames = 0
    cut_appearance_new_uid = 0
    cut_frames = 0
    reappear_frames = 0

    for k in range(K):
        for t in range(1, T):
            vp = p_vis[t - 1, k] > vis_thr
            vn = p_vis[t, k] > vis_thr
            if vp and vn:
                still_vis_frames += 1
                if obj_map[t, k] != obj_map[t - 1, k]:
                    if sc[t]:
                        cut_frames += 1
                        cut_appearance_new_uid += 1
                    else:
                        still_vis_uid_changes += 1
            elif (not vp) and vn:
                reappear_frames += 1

    U = len(set(int(u) for u in obj_map.flatten() if u >= 0))
    return {
        "U": U,
        "K": K,
        "U_over_K": U / max(K, 1),
        "still_visible_frames": still_vis_frames,
        "uid_changes_on_still_visible": still_vis_uid_changes,
        "uid_change_rate_still_visible": (
            still_vis_uid_changes / max(still_vis_frames, 1)
        ),
        "uid_changes_on_scene_cut": cut_appearance_new_uid,
        "scene_cut_still_visible_frames": cut_frames,
        "reappear_frames": reappear_frames,
    }


def analyze_reid(obj_map, p_vis, reid, new_obj, vis_thr=0.5):
    """Re-ID event stats + disappear→reappear uid consistency."""
    T, K = obj_map.shape
    reid_on_reappear = 0
    newobj_on_reappear = 0
    reappear_total = 0

    reid_same_uid = 0
    reid_checked = 0
    newobj_new_uid = 0
    newobj_checked = 0

    # last uid before disappear per slot
    last_uid_before_gap = [-1] * K

    for k in range(K):
        for t in range(T):
            vis = p_vis[t, k] > vis_thr
            uid = int(obj_map[t, k])

            if vis and uid >= 0:
                if t > 0 and not (p_vis[t - 1, k] > vis_thr):
                    # reappear frame
                    reappear_total += 1
                    prev_uid = last_uid_before_gap[k]
                    if reid[t, k] > 0.5:
                        reid_on_reappear += 1
                        if prev_uid >= 0:
                            reid_checked += 1
                            if uid == prev_uid:
                                reid_same_uid += 1
                    if new_obj[t, k] > 0.5:
                        newobj_on_reappear += 1
                        if prev_uid >= 0:
                            newobj_checked += 1
                            if uid != prev_uid:
                                newobj_new_uid += 1
                last_uid_before_gap[k] = uid
            elif t > 0 and (p_vis[t - 1, k] > vis_thr) and not vis:
                # just disappeared — remember uid
                u_prev = int(obj_map[t - 1, k])
                if u_prev >= 0:
                    last_uid_before_gap[k] = u_prev

    total_reid = int((reid > 0.5).sum())
    total_newobj = int((new_obj > 0.5).sum())

    return {
        "total_reid_events": total_reid,
        "total_new_object_events": total_newobj,
        "reappear_frames": reappear_total,
        "reid_on_reappear": reid_on_reappear,
        "new_object_on_reappear": newobj_on_reappear,
        "reid_rate_on_reappear": reid_on_reappear / max(reappear_total, 1),
        "new_object_rate_on_reappear": newobj_on_reappear / max(reappear_total, 1),
        "reid_uid_restored": reid_same_uid,
        "reid_uid_restore_checked": reid_checked,
        "reid_uid_restore_rate": reid_same_uid / max(reid_checked, 1),
        "new_object_fresh_uid": newobj_new_uid,
        "new_object_fresh_uid_checked": newobj_checked,
        "new_object_fresh_uid_rate": newobj_new_uid / max(newobj_checked, 1),
    }


def analyze_inventory_slots(enc, meta, vis_thr=0.5):
    """Quality of slot features aggregated into each inventory uid."""
    obj_map = enc["object_index_map"][0].cpu().numpy()
    p_vis = enc["p_visible_seq"][0].cpu().numpy()
    slots = enc["slots_seq"][0]  # (T,K,D)
    attn = enc["attention_normalized"][0]  # (T,K,N)
    T, K, _ = slots.shape

    mass_conc, spatial_disp = compute_slot_fragmentation(attn)

    uid_frames: dict[int, list] = defaultdict(list)
    uid_slots: dict[int, set] = defaultdict(set)

    for t in range(T):
        for k in range(K):
            if p_vis[t, k] > vis_thr:
                uid = int(obj_map[t, k])
                if uid >= 0:
                    uid_frames[uid].append((t, k))
                    uid_slots[uid].add(k)

    per_uid = []
    for m in meta["membership"]:
        uid = int(m["uid"])
        frames = uid_frames.get(uid, [])
        if not frames:
            per_uid.append({
                "uid": uid,
                "in_final_S": m["in_final_S"],
                "importance": m["importance"],
                "visible_frames": 0,
                "coherence": None,
                "first_mass_conc": None,
                "mean_mass_conc": None,
            })
            continue

        t0, k0 = frames[0]
        t1, k1 = frames[-1]
        v0 = F.normalize(slots[t0, k0], dim=-1)
        v1 = F.normalize(slots[t1, k1], dim=-1)
        coherence = float(torch.dot(v0, v1).item())

        concs = [float(mass_conc[k]) for _, k in frames]
        per_uid.append({
            "uid": uid,
            "in_final_S": m["in_final_S"],
            "importance": m["importance"],
            "visible_frames": len(frames),
            "n_slots_used": len(uid_slots[uid]),
            "coherence": coherence,
            "first_mass_conc": float(mass_conc[k0]),
            "mean_mass_conc": float(np.mean(concs)),
            "first_spatial_disp": float(spatial_disp[k0]),
        })

    in_s = [u for u in per_uid if u["in_final_S"]]
    coh = [u["coherence"] for u in in_s if u["coherence"] is not None]
    conc = [u["first_mass_conc"] for u in in_s if u["first_mass_conc"] is not None]

    return {
        "per_uid": per_uid,
        "mean_uid_coherence_in_S": float(np.mean(coh)) if coh else None,
        "mean_first_mass_conc_in_S": float(np.mean(conc)) if conc else None,
        "low_coherence_uids_in_S": [
            u["uid"] for u in in_s
            if u.get("coherence") is not None and u["coherence"] < 0.5
        ],
        "low_focus_uids_in_S": [
            u["uid"] for u in in_s
            if u.get("first_mass_conc") is not None and u["first_mass_conc"] < 0.35
        ],
    }


def process_one(model, item, device, num_frames, image_size):
    vp = Path(item["video_path"])
    enc, _, scene_cut = _encode(model, vp, num_frames, image_size, device)

    obj_map = enc["object_index_map"][0].cpu().numpy()
    p_vis = enc["p_visible_seq"][0].cpu().numpy()
    reid = enc["reid_events"][0].cpu().numpy()
    new_obj = enc["new_object_events"][0].cpu().numpy()

    state_feats = torch.cat([
        enc["states_seq"][0],
        enc["observations_seq"][0],
        enc["p_visible_seq"][0].unsqueeze(-1),
        enc["event_flags_seq"][0],
    ], dim=-1)
    meta = model.projector.build_inventory_meta(
        enc["slots_seq"][0], state_feats,
        enc["p_visible_seq"][0], enc["object_index_map"][0],
    )

    uid_m = analyze_uid(obj_map, p_vis, scene_cut)
    reid_m = analyze_reid(obj_map, p_vis, reid, new_obj)
    inv_m = analyze_inventory_slots(enc, meta)

    return {
        "video_name": item["video_name"],
        "type": item.get("type"),
        "type_name": item.get("type_name"),
        "question": item.get("question"),
        "uid": uid_m,
        "reid": reid_m,
        "inventory": inv_m,
        "meta_U": meta["U"],
        "meta_M": meta["M"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--stage3_checkpoint", required=True)
    ap.add_argument("--selection_file", default="outputs/viz_by_type/selection.json")
    ap.add_argument("--output", default="outputs/viz_by_type/uid_reid_inventory_audit.json")
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    selection = load_type_selection(
        "/root/autodl-tmp/Activitynet_Zero_Shot_QA/test_q.json",
        "/root/autodl-tmp/Activitynet_Zero_Shot_QA/test_a.json",
        Path("all_test"),
        Path(args.selection_file),
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_vqa_model(args.config, args.stage3_checkpoint, device)

    records = []
    for t in sorted(selection):
        rec = process_one(model, selection[t], device, args.num_frames, args.image_size)
        records.append(rec)
        print(
            f"[{rec['type_name']}] U/K={rec['uid']['U_over_K']:.2f} "
            f"uid_chg_still_vis={rec['uid']['uid_change_rate_still_visible']:.1%} "
            f"reid_restore={rec['reid']['reid_uid_restore_rate']:.1%} "
            f"inv_coh={rec['inventory']['mean_uid_coherence_in_S']}"
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(records, f, indent=2)

    # summary averages
    avg = {
        "uid_change_rate_still_visible": float(np.mean([
            r["uid"]["uid_change_rate_still_visible"] for r in records
        ])),
        "reid_uid_restore_rate": float(np.mean([
            r["reid"]["reid_uid_restore_rate"] for r in records
        ])),
        "new_object_rate_on_reappear": float(np.mean([
            r["reid"]["new_object_rate_on_reappear"] for r in records
        ])),
        "mean_uid_coherence_in_S": float(np.mean([
            r["inventory"]["mean_uid_coherence_in_S"] or 0 for r in records
        ])),
        "mean_U_over_K": float(np.mean([r["uid"]["U_over_K"] for r in records])),
    }
    print("\n=== AVG ===", json.dumps(avg, indent=2))
    with open(out.with_suffix(".summary.json"), "w") as f:
        json.dump({"records": len(records), "averages": avg}, f, indent=2)


if __name__ == "__main__":
    main()
