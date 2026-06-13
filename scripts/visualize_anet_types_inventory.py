#!/usr/bin/env python3
"""
Batch Stage-3 slot + inventory visualization for ActivityNet-QA question types.

For each official type (0–8), pick one representative test video, run the
standard inventory visualizer, and emit cross-type diagnostics focused on:

  1. Slot extraction quality (fragmentation, mass concentration, dispersion)
  2. Inventory policy: U unique clip objects → keep all if U ≤ max_objects,
     else prune to top-M by importance

Usage:
    python scripts/visualize_anet_types_inventory.py \\
        --stage3_checkpoint outputs/stage3_vqa_withoutlora/checkpoints/epoch02.ckpt \\
        --output_dir outputs/viz_by_type
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from scripts.visualize_stage3_inventory import (
    load_vqa_model,
    process_video,
    scene_cut_cfg_from_config,
    scene_cut_mask_from_frames,
)
from utils.config import load_config
from scripts.visualize_stage1_slot_grid import (
    _classify_fragmentation,
    collect_slot_position_stats,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

TYPE_NAMES = {
    0: "Motion",
    1: "Spatial",
    2: "Temporal",
    3: "YesNo",
    4: "Color",
    5: "Object",
    6: "Location",
    7: "Number",
    8: "Other",
}


def load_type_selection(
    qa_q: str,
    qa_a: str,
    video_dir: Path,
    selection_file: Path | None,
) -> dict[int, dict]:
    if selection_file and selection_file.exists():
        raw = json.load(selection_file.open())
        return {int(k): v for k, v in raw.items()}

    test_q = {ex["question_id"]: ex for ex in json.load(Path(qa_q).open())}
    by_type: dict[int, list] = defaultdict(list)
    for ex in json.load(Path(qa_a).open()):
        t = int(ex.get("type", -1))
        qid = ex["question_id"]
        qex = test_q.get(qid, {})
        vn = qex.get("video_name")
        if vn:
            by_type[t].append({
                "question_id": qid,
                "video_name": str(vn),
                "question": qex.get("question", ""),
                "answer": ex.get("answer", ""),
                "type": t,
                "type_name": TYPE_NAMES.get(t, str(t)),
            })

    selected: dict[int, dict] = {}
    used_videos: set[str] = set()
    for t in sorted(by_type):
        for item in by_type[t]:
            vp = video_dir / f"v_{item['video_name']}.mp4"
            if vp.exists() and item["video_name"] not in used_videos:
                item["video_path"] = str(vp)
                selected[t] = item
                used_videos.add(item["video_name"])
                break
    return selected


def diagnose_inventory(meta: dict, max_objects: int, slot_stats: dict) -> dict:
    """Check design intent + slot/inventory health metrics."""
    U = int(meta["U"])
    M = int(meta["M"])
    kept = list(meta["kept_uids"])
    dropped = list(meta["dropped_uids"])
    membership = meta["membership"]

    # --- inventory policy ---
    if U <= max_objects:
        policy_ok = len(dropped) == 0 and len(kept) == U
        policy_note = "U≤max_objects: all unique uids should be kept"
    else:
        policy_ok = len(kept) == max_objects and len(dropped) == U - max_objects
        policy_note = f"U>{max_objects}: keep top-{max_objects} by importance"

    # slot ↔ uid mapping
    slot_to_uids: dict[int, set[int]] = defaultdict(set)
    uid_slot_counts = []
    for m in membership:
        slots = m["slot_indices"]
        uid_slot_counts.append(len(slots))
        for s in slots:
            slot_to_uids[int(s)].add(int(m["uid"]))

    slot_reuse = {s: sorted(uids) for s, uids in slot_to_uids.items() if len(uids) > 1}
    multi_slot_uids = [
        {"uid": m["uid"], "slots": m["slot_indices"]}
        for m in membership if len(m["slot_indices"]) > 1
    ]

    # fragmentation on attention_normalized
    frag_flags = []
    conc_thr, disp_thr = 0.40, 0.06
    for k in range(slot_stats["num_slots"]):
        label = _classify_fragmentation(
            float(slot_stats["mass_concentration"][k]),
            float(slot_stats["spatial_dispersion"][k]),
            conc_thr,
            disp_thr,
        )
        frag_flags.append(label == "fragmented")
    fragmented_ratio = float(np.mean(frag_flags)) if frag_flags else 0.0

    return {
        "U": U,
        "M": M,
        "max_objects": max_objects,
        "kept_uids": kept,
        "dropped_uids": dropped,
        "policy_ok": policy_ok,
        "policy_note": policy_note,
        "slot_reuse": {str(k): v for k, v in slot_reuse.items()},
        "n_slot_reuse": len(slot_reuse),
        "multi_slot_uids": multi_slot_uids,
        "n_multi_slot_uids": len(multi_slot_uids),
        "avg_slots_per_uid": float(np.mean(uid_slot_counts)) if uid_slot_counts else 0.0,
        "max_slots_per_uid": int(max(uid_slot_counts)) if uid_slot_counts else 0,
        "fragmented_slot_ratio": fragmented_ratio,
        "mean_mass_concentration": float(np.mean(slot_stats["mass_concentration"])),
        "mean_spatial_dispersion": float(np.mean(slot_stats["spatial_dispersion"])),
        "mean_centroid_std": float(slot_stats["mean_centroid_std"]),
    }


def collect_slot_stats_from_encode(enc: dict) -> dict:
    attn = torch.from_numpy(enc["attention_normalized"][0].cpu().numpy())
    return collect_slot_position_stats(attn, attn_key="attention_normalized")


def plot_cross_type_summary(records: list[dict], out_dir: Path):
    """Bar charts: U, M, fragmented ratio, slot reuse per type."""
    types = [r["type"] for r in records]
    labels = [f"{t}\n{TYPE_NAMES.get(t, '')}" for t in types]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    x = np.arange(len(types))
    U = [r["diag"]["U"] for r in records]
    M = [r["diag"]["M"] for r in records]
    max_m = records[0]["diag"]["max_objects"] if records else 16

    ax = axes[0, 0]
    ax.bar(x - 0.2, U, 0.4, label="U (unique clip objects)", color="#4C72B0")
    ax.bar(x + 0.2, M, 0.4, label=f"|S| kept (cap={max_m})", color="#55A868")
    ax.axhline(max_m, color="red", ls="--", lw=1, label="max_objects")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("Inventory size: U vs |S|")
    ax.legend(fontsize=8)
    ax.set_ylabel("count")

    ax = axes[0, 1]
    frag = [100 * r["diag"]["fragmented_slot_ratio"] for r in records]
    ax.bar(x, frag, color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("Fragmented slot ratio (%)")
    ax.set_ylabel("% slots fragmented")

    ax = axes[1, 0]
    reuse = [r["diag"]["n_slot_reuse"] for r in records]
    ax.bar(x, reuse, color="#8172B2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("Slots reused by >1 uid")
    ax.set_ylabel("count")

    ax = axes[1, 1]
    policy_colors = ["#55A868" if r["diag"]["policy_ok"] else "#C44E52" for r in records]
    ax.bar(x, [1] * len(types), color=policy_colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticks([])
    ax.set_title("Inventory policy OK (green=yes, red=no)")

    fig.suptitle(
        "ActivityNet-QA per-type slot/inventory diagnostics (Stage 3)",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "cross_type_summary.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def write_report(records: list[dict], out_dir: Path):
    lines = [
        "# ActivityNet-QA per-type slot & inventory diagnostics",
        "",
        "Design intent: collect all **U** unique clip-level object uids from "
        "`object_index_map`; if **U ≤ max_objects**, keep all; if **U > max_objects**, "
        "prune to top-M by importance.",
        "",
        "| Type | Video | Question | U | |S| | Pruned? | Policy OK | Frag% | Slot reuse |",
        "|------|-------|----------|---|-----|---------|-----------|-------|------------|",
    ]
    for r in records:
        d = r["diag"]
        pruned = "yes" if d["dropped_uids"] else "no"
        pol = "✓" if d["policy_ok"] else "✗"
        q = r["question"][:40] + ("…" if len(r["question"]) > 40 else "")
        lines.append(
            f"| {r['type_name']} | `{r['video_name']}` | {q} | "
            f"{d['U']} | {d['M']} | {pruned} | {pol} | "
            f"{100*d['fragmented_slot_ratio']:.0f}% | {d['n_slot_reuse']} |"
        )

    lines.extend([
        "",
        "## Key findings",
        "",
    ])

    n_policy_fail = sum(1 for r in records if not r["diag"]["policy_ok"])
    n_pruned = sum(1 for r in records if r["diag"]["dropped_uids"])
    avg_frag = np.mean([r["diag"]["fragmented_slot_ratio"] for r in records])
    avg_reuse = np.mean([r["diag"]["n_slot_reuse"] for r in records])

    lines.append(
        f"- Inventory policy: **{len(records) - n_policy_fail}/{len(records)}** "
        f"videos follow U→S rules correctly."
    )
    lines.append(
        f"- Pruning triggered (U > max_objects): **{n_pruned}/{len(records)}** videos "
        f"(max_objects={records[0]['diag']['max_objects'] if records else 16})."
    )
    lines.append(
        f"- Mean fragmented slot ratio: **{100*avg_frag:.1f}%** across types."
    )
    lines.append(
        f"- Mean slots reused by multiple uids: **{avg_reuse:.1f}** per video."
    )
    lines.append("")
    lines.append("## Per-video outputs")
    lines.append("")
    for r in records:
        sub = out_dir / f"type{r['type']:02d}_{r['type_name']}" / f"v_{r['video_name']}"
        lines.append(f"- **{r['type_name']}** (`{r['video_name']}`): `{sub}/`")
        lines.append(
            f"  - slot reuse: {r['diag']['slot_reuse'] or 'none'}; "
            f"multi-slot uids: {r['diag']['n_multi_slot_uids']}"
        )

    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--stage3_checkpoint", required=True)
    ap.add_argument("--output_dir", default="outputs/viz_by_type")
    ap.add_argument(
        "--selection_file",
        default="outputs/viz_by_type/selection.json",
    )
    ap.add_argument(
        "--qa_file",
        default="/root/autodl-tmp/Activitynet_Zero_Shot_QA/test_q.json",
    )
    ap.add_argument(
        "--test_a",
        default="/root/autodl-tmp/Activitynet_Zero_Shot_QA/test_a.json",
    )
    ap.add_argument("--video_dir", default="all_test")
    ap.add_argument("--num_frames", type=int, default=100)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--per_slot_files", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selection = load_type_selection(
        args.qa_file,
        args.test_a,
        Path(args.video_dir),
        Path(args.selection_file) if args.selection_file else None,
    )
    if not selection:
        raise SystemExit("No videos selected for any type.")

    with open(out_dir / "selection.json", "w") as f:
        json.dump({str(k): v for k, v in selection.items()}, f, indent=2)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    scene_cut_cfg = scene_cut_cfg_from_config(cfg)
    model = load_vqa_model(args.config, args.stage3_checkpoint, device)
    max_objects = int(model.projector.max_objects)

    records = []
    for t in sorted(selection):
        item = selection[t]
        vp = Path(item["video_path"])
        type_name = TYPE_NAMES.get(t, str(t))
        sub_out = out_dir / f"type{t:02d}_{type_name}"
        logging.info(f"=== type {t} {type_name}: {vp.name} ===")

        summary = process_video(
            model,
            vp,
            sub_out,
            args.num_frames,
            args.image_size,
            device,
            per_slot_files=args.per_slot_files,
            scene_cut_cfg=scene_cut_cfg,
        )

        # Re-encode for slot stats (process_video doesn't return enc)
        from data.video_chatgpt_dataset import load_video

        frames_raw = load_video(str(vp), num_frames=args.num_frames, image_size=args.image_size)
        frames = torch.from_numpy(frames_raw).float().permute(0, 3, 1, 2) / 255.0
        mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
        std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
        frames = ((frames - mean) / std).unsqueeze(0).to(device)
        scene_cut_t, _ = scene_cut_mask_from_frames(frames_raw, device, scene_cut_cfg)
        enc = model.encode_video(frames, scene_cut_mask=scene_cut_t)
        slot_stats = collect_slot_stats_from_encode(enc)

        meta = model.projector.build_inventory_meta(
            enc["slots_seq"][0],
            torch.cat([
                enc["states_seq"][0],
                enc["observations_seq"][0],
                enc["p_visible_seq"][0].unsqueeze(-1),
                enc["event_flags_seq"][0],
            ], dim=-1),
            enc["p_visible_seq"][0],
            enc["object_index_map"][0],
        )
        diag = diagnose_inventory(meta, max_objects, slot_stats)

        record = {
            "type": t,
            "type_name": type_name,
            "video_name": item["video_name"],
            "question_id": item["question_id"],
            "question": item["question"],
            "gt_answer": item["answer"],
            "summary": summary,
            "diag": diag,
            "slot_stats": {
                k: (v.tolist() if hasattr(v, "tolist") else v)
                for k, v in slot_stats.items()
                if k not in ("attn_key",)
            },
        }
        records.append(record)

        diag_path = sub_out / f"v_{item['video_name']}" / "diagnostics.json"
        with open(diag_path, "w") as f:
            json.dump(record, f, indent=2)

        logging.info(
            f"  U={diag['U']} |S|={diag['M']} policy_ok={diag['policy_ok']} "
            f"frag={100*diag['fragmented_slot_ratio']:.0f}% "
            f"slot_reuse={diag['n_slot_reuse']}"
        )

    with open(out_dir / "all_types_diagnostics.json", "w") as f:
        json.dump(records, f, indent=2)

    plot_cross_type_summary(records, out_dir)
    write_report(records, out_dir)
    logging.info(f"Done → {out_dir}")


if __name__ == "__main__":
    main()
