"""
Compare Stage 1 ablation diagnostic results.

After running scripts/run_stage1_ablation.sh <tag> (each writes
outputs/stage1_*_<tag>/diag/batch_summary.json), this script reads the
summaries and prints a comparison table sorted by the most useful metrics for
diagnosing positional collapse.

Built-in tag groups
  Architecture ablation: a1 a2 a3 a4 phaseB
  Loss verification    : a1 b1 b2 b3 b4
    A1 = healthy 5k baseline    (pure L_recon)
    B1 = long pure L_recon 30k  (tests step-count hypothesis)
    B2 = + L_reg only           (tests L_reg)
    B3 = + L_CL only            (tests L_CL)
    B4 = + L_SC only            (tests L_SC)

Usage:
    python scripts/compare_ablations.py                       # default architecture set
    python scripts/compare_ablations.py --preset verify       # loss verification set
    python scripts/compare_ablations.py --tags a1 b3 b4
    python scripts/compare_ablations.py --tag_dirs '{"a1":"outputs/foo/diag"}'
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_TAG_DIRS = {
    "a1": "outputs/stage1_ablation_a1/diag",
    "a2": "outputs/stage1_ablation_a2/diag",
    "a3": "outputs/stage1_ablation_a3/diag",
    "a4": "outputs/stage1_ablation_a4/diag",
    "b1": "outputs/stage1_verify_b1/diag",
    "b2": "outputs/stage1_verify_b2/diag",
    "b3": "outputs/stage1_verify_b3/diag",
    "b4": "outputs/stage1_verify_b4/diag",
    "phaseB": "outputs/stage1_phaseB/diag",
    "routeC": "outputs/stage1_routeC/diag",
    "routeC_rescue": "outputs/stage1_routeC_rescue/diag",
}

PRESETS = {
    "arch": ["a1", "a2", "a3", "a4", "phaseB"],
    "verify": ["a1", "b1", "b2", "b3", "b4"],
    "rescue": ["a1", "b3", "routeC", "routeC_rescue"],
    "all": ["a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "phaseB",
            "routeC", "routeC_rescue"],
}

ATTN_KEY = "attention"  # primary attention to compare on


def load_summary(diag_dir: Path) -> dict | None:
    js = diag_dir / "batch_summary.json"
    if not js.exists():
        return None
    return json.loads(js.read_text())


def fmt_row(tag: str, summary: dict | None) -> str:
    if summary is None:
        return f"{tag:>14s} | (no batch_summary.json)"
    s = summary["summary"].get(ATTN_KEY, {})
    if not s:
        return f"{tag:>14s} | (no '{ATTN_KEY}' summary)"
    pos = s["positional_slot_ratio"] * 100
    dyn = s["dynamic_slot_ratio"] * 100
    dead = (s.get("dead_slot_ratio") or 0) * 100
    frag = (s.get("fragmented_slot_ratio") or 0) * 100
    conc = s.get("median_mass_concentration_overall")
    disp = s.get("median_spatial_dispersion_overall")
    frag_part = ""
    if conc is not None and disp is not None:
        frag_part = f" | conc={conc:.2f}  disp={disp:.3f}  frag={frag:4.1f}%"
    return (
        f"{tag:>14s} | "
        f"videos={s['num_videos']:3d}  K={s['num_slots']:2d}  | "
        f"median_std={s['median_centroid_std_overall']:.4f}  "
        f"p25/p75={s['p25_centroid_std_overall']:.4f}/{s['p75_centroid_std_overall']:.4f}  | "
        f"positional={pos:5.1f}%  "
        f"dynamic={dyn:5.1f}%  "
        f"dead={dead:5.1f}%"
        f"{frag_part}  | "
        f"verdict={summary.get('verdicts', {}).get(ATTN_KEY, '?')}"
    )


def per_slot_table(summaries: dict[str, dict]) -> str:
    lines = ["", "Per-slot median centroid_std (attention):"]
    tags = list(summaries.keys())
    max_k = 0
    rows = {}
    for tag, summary in summaries.items():
        if summary is None:
            rows[tag] = None
            continue
        per = summary["summary"][ATTN_KEY]["per_slot_centroid_std_median"]
        rows[tag] = per
        max_k = max(max_k, len(per))
    header = "  slot | " + "  ".join(f"{t:>8s}" for t in tags)
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for k in range(max_k):
        cells = []
        for t in tags:
            r = rows[t]
            if r is None or k >= len(r):
                cells.append(f"{'-':>8s}")
            else:
                cells.append(f"{r[k]:>8.4f}")
        lines.append(f"  {k:>4d} | " + "  ".join(cells))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", default=".",
        help="Workspace root (defaults to CWD). Tag paths are resolved as "
             "{root}/<diag_dir>.",
    )
    parser.add_argument(
        "--tags", nargs="+", default=None,
        help="Tags to compare. Defaults to --preset value.",
    )
    parser.add_argument(
        "--preset", choices=list(PRESETS.keys()), default="arch",
        help="Convenience preset for --tags. 'arch' = architecture ablation, "
             "'verify' = loss verification, 'all' = everything.",
    )
    parser.add_argument(
        "--tag_dirs", default=None,
        help="Optional JSON dict of {tag: diag_dir} overriding defaults.",
    )
    args = parser.parse_args()
    if args.tags is None:
        args.tags = PRESETS[args.preset]

    overrides = {}
    if args.tag_dirs is not None:
        overrides = json.loads(Path(args.tag_dirs).read_text()) if Path(args.tag_dirs).exists() else json.loads(args.tag_dirs)

    summaries: dict[str, dict | None] = {}
    for tag in args.tags:
        diag_dir = Path(args.root) / (overrides.get(tag) or DEFAULT_TAG_DIRS.get(tag, f"outputs/stage1_ablation_{tag}/diag"))
        summaries[tag] = load_summary(diag_dir)

    print("=" * 110)
    print("Stage 1 ablation comparison (lower median_std + lower positional% + higher dynamic% = better)")
    print("=" * 110)
    for tag, summary in summaries.items():
        print(fmt_row(tag, summary))
    print()
    print(per_slot_table(summaries))

    # Pick winner: highest dynamic_slot_ratio, ties broken by lower dead_slot_ratio
    scored = []
    for tag, summary in summaries.items():
        if summary is None:
            continue
        s = summary["summary"].get(ATTN_KEY, {})
        if not s:
            continue
        scored.append(
            (
                s["dynamic_slot_ratio"],
                -(s.get("dead_slot_ratio") or 0),
                -s["median_centroid_std_overall"] * -1,  # higher median_std is better
                tag,
            )
        )
    if scored:
        scored.sort(reverse=True)
        print()
        print(f"Recommended winner: {scored[0][-1].upper()}")
        if len(scored) > 1:
            ranking = " > ".join(t.upper() for *_, t in scored)
            print(f"Ranking          : {ranking}")


if __name__ == "__main__":
    main()
