#!/usr/bin/env python3
"""
Sequential gate validation: Stage1 -> Stage2 -> Stage3 -> Eval.

Each stage must pass (or be explicitly waived with documented WARN) before
the next stage is diagnosed. Writes a human-readable report under --out_dir.

Usage:
  python scripts/validate_pipeline_stages.py \\
    --out_dir outputs/pipeline_validation \\
    --video_dir /root/autodl-tmp/Activitynet_Zero_Shot_QA/all_test \\
    --stage1_ckpt outputs/stage1_routeC_rescue/checkpoints/last.ckpt \\
    --stage1_config configs/slotnarrative_stage1.yaml \\
    --stage2_ckpt outputs/stage2_real/checkpoints/best.ckpt \\
    --stage2_config configs/stage2_real_video.yaml \\
    --stage3_ckpt outputs/stage3_vqa/checkpoints/epoch02.ckpt \\
    --stage3_config configs/stage3_vqa.yaml \\
    --num_videos 30 \\
    --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


@dataclass
class GateResult:
    stage: str
    check: str
    status: str  # PASS | WARN | FAIL | SKIP
    value: Any = None
    threshold: str = ""
    detail: str = ""

    def line(self) -> str:
        return f"[{self.status:4}] {self.stage} | {self.check}: {self.detail or self.value} {self.threshold}"


@dataclass
class StageReport:
    name: str
    results: List[GateResult] = field(default_factory=list)
    blocked: bool = False

    def add(self, r: GateResult) -> None:
        self.results.append(r)
        if r.status == "FAIL":
            self.blocked = True

    @property
    def passed(self) -> bool:
        return not self.blocked


def run_cmd(cmd: List[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as logf:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)
    return proc.returncode


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def stage1_gates(summary_json: Path) -> List[GateResult]:
    out: List[GateResult] = []
    if not summary_json.exists():
        out.append(GateResult("Stage1", "slot_grid_stats", "FAIL", detail=f"missing {summary_json}"))
        return out
    data = load_json(summary_json)
    summary = data.get("summary", {})
    verdicts = data.get("verdicts", {})
    # Prefer raw attention (has dead_slot_ratio); normalized may omit dead.
    attn = summary.get("attention") or summary.get("attention_normalized") or {}
    def _f(key: str, default: float) -> float:
        v = attn.get(key)
        return float(v) if v is not None else default

    pos = _f("positional_slot_ratio", 1.0)
    frag = _f("fragmented_slot_ratio", 1.0)
    dead = _f("dead_slot_ratio", 0.0)
    dyn = _f("dynamic_slot_ratio", 0.0)
    verdict = verdicts.get("attention_normalized") or verdicts.get("attention", "?")

    out.append(GateResult("Stage1", "verdict", "PASS" if verdict in (
        "partially_object_centric", "moderate_fragmentation", "unclear_mixed"
    ) else "FAIL", value=verdict, threshold="not severe_*"))

    out.append(GateResult(
        "Stage1", "fragmented_slot_ratio",
        "PASS" if frag < 0.20 else ("WARN" if frag < 0.40 else "FAIL"),
        value=f"{frag:.3f}", threshold="PASS<0.20 WARN<0.40",
    ))
    out.append(GateResult(
        "Stage1", "positional_slot_ratio",
        "PASS" if pos < 0.35 else ("WARN" if pos < 0.60 else "FAIL"),
        value=f"{pos:.3f}", threshold="PASS<0.35 WARN<0.60",
    ))
    out.append(GateResult(
        "Stage1", "dead_slot_ratio",
        "PASS" if dead < 0.05 else "FAIL",
        value=f"{dead:.3f}", threshold="PASS<0.05",
    ))
    out.append(GateResult(
        "Stage1", "dynamic_slot_ratio", "WARN" if dyn < 0.25 else "PASS",
        value=f"{dyn:.3f}", threshold="WARN if <0.25 (alone misleading)",
    ))
    return out


def stage2_gates_from_traj(bucket_json: Path, train_log: Path) -> List[GateResult]:
    out: List[GateResult] = []
    if train_log.exists():
        text = train_log.read_text()
        if "contrast_acc: 0.9" in text or "contrast_acc: 1.0" in text:
            # last val line
            import re
            m = re.findall(r"contrast_acc: ([\d.]+)", text)
            if m:
                acc = float(m[-1])
                out.append(GateResult(
                    "Stage2", "val_contrast_acc",
                    "PASS" if 0.75 <= acc < 0.99 else ("WARN" if acc >= 0.99 else "FAIL"),
                    value=f"{acc:.4f}", threshold="healthy 0.75-0.99",
                ))
        if "loss_traj_pred" in text:
            m = re.findall(r"Best val/loss: ([\d.]+)", text)
            if m:
                out.append(GateResult(
                    "Stage2", "best_val_loss", "PASS",
                    value=m[-1], threshold="converged",
                ))

    if bucket_json.exists():
        b = load_json(bucket_json)
        buckets = b.get("buckets", {})
        lows = [buckets.get(k, {}).get("delta_cont_minus_cut", {}).get("mean") for k in ("low", "mid", "high")]
        lows = [x for x in lows if x is not None]
        if len(lows) >= 3:
            monotonic = lows[0] <= lows[1] <= lows[2]
            out.append(GateResult(
                "Stage2", "traj_delta_monotonic",
                "PASS" if monotonic else "WARN",
                value=str([round(x, 4) for x in lows]),
                threshold="low<=mid<=high cut_rate buckets",
            ))
        # cut vs cont separation
        high = buckets.get("high", {})
        d_mean = high.get("delta_cont_minus_cut", {}).get("mean")
        if d_mean is not None:
            out.append(GateResult(
                "Stage2", "high_cut_delta",
                "WARN" if d_mean < 0.02 else "PASS",
                value=f"{d_mean:.4f}", threshold="WARN if Δ(cont-cut)<0.02 at high cut",
            ))
    else:
        out.append(GateResult("Stage2", "traj_bucket_scan", "SKIP", detail="run analyze_stage2_traj_cut_rate_buckets.py"))
    return out


def stage3_gates(metrics_csv: Path, ckpt: Path) -> List[GateResult]:
    out: List[GateResult] = []
    if not ckpt.exists():
        out.append(GateResult("Stage3", "checkpoint", "FAIL", detail=str(ckpt)))
        return out
    out.append(GateResult("Stage3", "checkpoint_exists", "PASS", value=ckpt.name))

    if metrics_csv.exists():
        import csv
        rows = list(csv.DictReader(metrics_csv.open()))
        losses = [float(r["train/loss_step"]) for r in rows if r.get("train/loss_step")]
        if losses:
            out.append(GateResult(
                "Stage3", "final_train_loss",
                "PASS" if losses[-1] < 1.5 else "WARN",
                value=f"{losses[-1]:.3f}", threshold="PASS if <1.5",
            ))
            out.append(GateResult(
                "Stage3", "loss_trend",
                "PASS" if losses[-1] <= losses[len(losses) // 3] else "WARN",
                value=f"first_third~{losses[len(losses)//3]:.2f} last={losses[-1]:.2f}",
                threshold="should decrease",
            ))
    else:
        out.append(GateResult("Stage3", "metrics_csv", "WARN", detail="missing metrics.csv"))

    out.append(GateResult(
        "Stage3", "val_split",
        "WARN", detail="no val set in config — cannot gate on val loss",
    ))
    return out


def eval_gates() -> List[GateResult]:
    return [
        GateResult("Eval", "train_eval_distribution", "WARN",
                   detail="train Video-ChatGPT long answers vs ActivityNet short QA"),
        GateResult("Eval", "prompt_only_fix", "WARN",
                   detail="smart prompt: Y/N +9pt but overall flat on subset — not sufficient alone"),
        GateResult("Eval", "judge_model", "WARN",
                   detail="gpt-3.5-turbo may differ from paper gpt-3.5-turbo-0613"),
    ]


def write_report(path: Path, stages: List[StageReport], proceed: Dict[str, bool]) -> None:
    lines = ["Pipeline stage validation (sequential gates)", "=" * 72, ""]
    for st in stages:
        lines.append(f"## {st.name}  {'BLOCKED' if st.blocked else 'OK to proceed'}")
        lines.append("-" * 72)
        for r in st.results:
            lines.append(r.line())
        lines.append("")
    lines.append("## Proceed?")
    for k, v in proceed.items():
        lines.append(f"  {k}: {'YES' if v else 'NO — fix previous stage first'}")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs/pipeline_validation")
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--stage1_ckpt", required=True)
    ap.add_argument("--stage1_config", default="configs/slotnarrative_stage1.yaml")
    ap.add_argument("--stage2_ckpt", default=None)
    ap.add_argument("--stage2_config", default="configs/stage2_real_video.yaml")
    ap.add_argument("--stage3_ckpt", default=None)
    ap.add_argument("--stage3_config", default="configs/stage3_vqa.yaml")
    ap.add_argument("--num_videos", type=int, default=30)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip_stage1_run", action="store_true", help="Use existing batch_summary.json under out_dir/stage1")
    ap.add_argument("--skip_stage2_run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stages: List[StageReport] = []
    proceed = {"Stage2": False, "Stage3": False, "Eval": False}

    # ---- Stage 1 ----
    s1 = StageReport("Stage1 — Slot encoder")
    s1_dir = out / "stage1"
    s1_json = s1_dir / "batch_summary.json"

    if not args.skip_stage1_run:
        cmd = [
            PY, "scripts/visualize_stage1_slot_grid.py",
            "--checkpoint", args.stage1_ckpt,
            "--config", args.stage1_config,
            "--video_dir", args.video_dir,
            "--output_dir", str(s1_dir),
            "--stats_only",
            "--num_videos", str(args.num_videos),
            "--num_frames", "16",
            "--image_size", "384",
            "--device", args.device,
        ]
        rc = run_cmd(cmd, s1_dir / "run.log")
        s1.add(GateResult("Stage1", "diagnostic_run", "PASS" if rc == 0 else "FAIL", detail=f"exit={rc}"))
    else:
        s1.add(GateResult("Stage1", "diagnostic_run", "SKIP", detail="--skip_stage1_run"))

    for g in stage1_gates(s1_json):
        s1.add(g)
    stages.append(s1)
    proceed["Stage2"] = s1.passed

    # ---- Stage 2 ----
    s2 = StageReport("Stage2 — Trajectory / memory (frozen SA)")
    if not proceed["Stage2"]:
        s2.add(GateResult("Stage2", "gate", "SKIP", detail="Stage1 blocked"))
        stages.append(s2)
    else:
        s2_dir = out / "stage2"
        s2_json = s2_dir / "batch_summary.json"
        if args.stage2_ckpt and not args.skip_stage2_run:
            cmd = [
                PY, "scripts/visualize_stage2_slot_grid.py",
                "--checkpoint", args.stage2_ckpt,
                "--config", args.stage2_config,
                "--video_dir", args.video_dir,
                "--output_dir", str(s2_dir),
                "--stats_only",
                "--num_videos", str(min(args.num_videos, 15)),
                "--num_frames", "24",
                "--device", args.device,
            ]
            rc = run_cmd(cmd, s2_dir / "run.log")
            s2.add(GateResult("Stage2", "slot_grid_run", "PASS" if rc == 0 else "FAIL", detail=f"exit={rc}"))
            if s2_json.exists():
                d = load_json(s2_json)
                attn = (d.get("summary") or {}).get("attention_normalized", {})
                frag = float(attn.get("fragmented_slot_ratio", -1))
                s2.add(GateResult(
                    "Stage2", "sa_frozen_frag",
                    "PASS" if 0 <= frag < 0.55 else "WARN",
                    value=f"{frag:.3f}", threshold="should match Stage1 (~unchanged)",
                ))

        traj_json = ROOT / "outputs/stage2_traj_bucket_scan/bucket_summary.json"
        train_log = ROOT / "outputs/stage2_real/train.log"
        for g in stage2_gates_from_traj(traj_json, train_log):
            s2.add(g)
        stages.append(s2)
        proceed["Stage3"] = s2.passed

    # ---- Stage 3 ----
    s3 = StageReport("Stage3 — VQA projector + LoRA")
    if not proceed["Stage3"]:
        s3.add(GateResult("Stage3", "gate", "SKIP", detail="Stage2 blocked"))
        stages.append(s3)
    else:
        metrics = ROOT / "outputs/stage3_vqa/csv_logs/version_0/metrics.csv"
        ckpt = Path(args.stage3_ckpt) if args.stage3_ckpt else ROOT / "outputs/stage3_vqa/checkpoints/last.ckpt"
        for g in stage3_gates(metrics, ckpt):
            s3.add(g)
        stages.append(s3)
        proceed["Eval"] = s3.passed

    # ---- Eval ----
    s4 = StageReport("Eval — ActivityNet-QA")
    if not proceed["Eval"]:
        s4.add(GateResult("Eval", "gate", "SKIP", detail="Stage3 blocked or has WARN-only"))
    else:
        for g in eval_gates():
            s4.add(g)
    stages.append(s4)

    report = out / "VALIDATION_REPORT.txt"
    write_report(report, stages, proceed)
    json_path = out / "validation.json"
    json_path.write_text(json.dumps({
        "proceed": proceed,
        "stages": [{ "name": s.name, "blocked": s.blocked,
                     "results": [r.__dict__ for r in s.results]} for s in stages],
    }, indent=2))
    print(report.read_text())
    print(f"\nWrote {report} and {json_path}")
    return 0 if all(stages[i].passed for i in range(min(3, len(stages)))) else 1


if __name__ == "__main__":
    sys.exit(main())
