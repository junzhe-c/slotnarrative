"""
Diagnose the yes-bias root cause: train answer polarity & per-type eval.

Three reports written under --output_dir:
  1. train_polarity.txt/json  — train_100k answer polarity, overall + on the
     "discriminative" (auxiliary-verb-led) question subset that maps to
     ActivityNet-QA yes/no questions.
  2. test_per_type.txt/json   — official ActivityNet-QA `type` distribution and,
     if a scored eval jsonl is given, per-type judge accuracy + mean score
     (joined by question_id). This is the "not just loss" breakdown.
  3. rebalance_plan.txt        — concrete counts to balance yes/no in training.

Usage:
    python scripts/analyze_train_answer_distribution.py \\
        --train_json train_100k.json \\
        --test_q /root/autodl-tmp/Activitynet_Zero_Shot_QA/test_q.json \\
        --test_a /root/autodl-tmp/Activitynet_Zero_Shot_QA/test_a.json \\
        --scored outputs/eval_epoch2/activitynet.scored.jsonl \\
                 outputs/eval_test_epoch2/activitynet.scored.jsonl \\
        --output_dir outputs/train_answer_analysis
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


AUX_LEAD = re.compile(
    r"^(is|are|am|was|were|do|does|did|has|have|had|can|could|will|would|"
    r"should|shall|may|might|must)\b",
    re.IGNORECASE,
)
WH_LEAD = re.compile(r"^(what|where|when|who|whom|whose|which|why|how)\b", re.IGNORECASE)


def load_json_or_jsonl(path: str):
    txt = Path(path).read_text().strip()
    if not txt:
        return []
    if txt[0] == "[":
        return json.loads(txt)
    return [json.loads(l) for l in txt.splitlines() if l.strip()]


def polarity(ans: str) -> str:
    a = str(ans).strip().lower()
    if a == "yes" or a.startswith("yes,") or a.startswith("yes.") or a.startswith("yes "):
        return "yes"
    if a == "no" or a.startswith("no,") or a.startswith("no.") or a.startswith("no "):
        return "no"
    return "open/desc"


def q_kind(q: str) -> str:
    """Heuristic question-type for the (unlabeled) train set."""
    ql = q.strip().lower()
    if "what color" in ql or ql.startswith("what colour") or " color" in ql[:20]:
        return "color"
    if ql.startswith(("how many", "how much")) or "number of" in ql:
        return "number"
    if WH_LEAD.match(ql):
        return "open-wh"
    if AUX_LEAD.match(ql):
        return "discriminative(yes/no-style)"
    return "other"


# ---------------------------------------------------------------- train report
def analyze_train(train_json: str, out_dir: Path) -> dict:
    data = load_json_or_jsonl(train_json)

    def get_q(r):
        return str(r.get("q") or r.get("question") or "")

    def get_a(r):
        if "conversations" in r:
            g = [c for c in r["conversations"] if c.get("from") == "gpt"]
            return g[0]["value"] if g else ""
        return str(r.get("a") or r.get("answer") or "")

    overall = Counter()
    by_kind_pol = defaultdict(Counter)
    kind_count = Counter()
    lengths = []
    for r in data:
        q, a = get_q(r), get_a(r)
        pol = polarity(a)
        k = q_kind(q)
        overall[pol] += 1
        by_kind_pol[k][pol] += 1
        kind_count[k] += 1
        lengths.append(len(a.split()))

    disc = by_kind_pol["discriminative(yes/no-style)"]
    n_disc = sum(disc.values())
    yn_yes, yn_no = disc.get("yes", 0), disc.get("no", 0)

    report = {
        "n_total": len(data),
        "overall_polarity": dict(overall),
        "avg_answer_words": (sum(lengths) // max(len(lengths), 1)),
        "kind_count": dict(kind_count),
        "discriminative_subset": {
            "n": n_disc,
            "yes": yn_yes,
            "no": yn_no,
            "open/desc": disc.get("open/desc", 0),
            "yes_to_no_ratio": (yn_yes / yn_no) if yn_no else float("inf"),
        },
        "by_kind_polarity": {k: dict(v) for k, v in by_kind_pol.items()},
    }

    lines = [
        "TRAIN answer-polarity diagnosis (yes-bias root cause)",
        "=" * 60,
        f"total QA pairs: {report['n_total']}",
        f"avg answer length: {report['avg_answer_words']} words",
        "",
        "Overall answer polarity:",
    ]
    for p in ("yes", "no", "open/desc"):
        c = overall.get(p, 0)
        lines.append(f"  {p:10s}: {c:7d} ({c / len(data):.4f})")
    yes_no_ratio = overall.get("yes", 0) / max(overall.get("no", 0), 1)
    lines.append(f"  >>> overall Yes:No = {yes_no_ratio:.1f} : 1")
    lines += [
        "",
        "Question-kind counts (heuristic):",
    ]
    for k, c in kind_count.most_common():
        lines.append(f"  {k:32s}: {c:7d}")
    lines += [
        "",
        "Discriminative subset (aux-verb-led; maps to ActivityNet-QA yes/no):",
        f"  n = {n_disc}",
        f"  yes       : {yn_yes} ({yn_yes / max(n_disc,1):.3f})",
        f"  no        : {yn_no} ({yn_no / max(n_disc,1):.3f})",
        f"  open/desc : {disc.get('open/desc',0)} ({disc.get('open/desc',0)/max(n_disc,1):.3f})",
        f"  >>> Yes:No = {report['discriminative_subset']['yes_to_no_ratio']:.1f} : 1",
        "",
        "INTERPRETATION:",
        "  The model almost never sees a 'No' (or short-negation) target in",
        "  training, so at eval it defaults to 'Yes + fluent justification'.",
        "  This is a DATA problem; architecture changes (dual-channel) cannot fix it.",
    ]
    (out_dir / "train_polarity.txt").write_text("\n".join(lines))
    (out_dir / "train_polarity.json").write_text(json.dumps(report, indent=2))
    return report


# ----------------------------------------------------------- test per-type report
def analyze_test(test_q, test_a, scored_paths, out_dir: Path) -> dict:
    answers = load_json_or_jsonl(test_a)
    questions = {r["question_id"]: r.get("question", "") for r in load_json_or_jsonl(test_q)}
    qid_type = {r["question_id"]: str(r.get("type")) for r in answers}
    qid_gt = {r["question_id"]: str(r.get("answer")) for r in answers}

    type_count = Counter(qid_type.values())
    # sample questions per type (self-documenting the numeric codes)
    type_samples = defaultdict(list)
    for qid, t in qid_type.items():
        if len(type_samples[t]) < 2:
            type_samples[t].append(questions.get(qid, ""))

    result = {
        "type_count": dict(type_count),
        "type_samples": {t: type_samples[t] for t in type_count},
        "per_eval": {},
    }

    for sp in scored_paths:
        if not Path(sp).exists():
            continue
        rows = load_json_or_jsonl(sp)
        # judge_pred: "yes"/"no" => correct or not (official ANet-QA accuracy)
        per_type = defaultdict(lambda: {"n": 0, "correct": 0, "score_sum": 0.0,
                                         "gt_no_n": 0, "gt_no_correct": 0})
        for r in rows:
            qid = r.get("question_id")
            t = qid_type.get(qid)
            if t is None:
                continue
            jp = str(r.get("judge_pred", "")).strip().lower()
            correct = jp.startswith("yes")
            try:
                sc = float(r.get("judge_score", 0))
            except (TypeError, ValueError):
                sc = 0.0
            d = per_type[t]
            d["n"] += 1
            d["correct"] += int(correct)
            d["score_sum"] += sc
            if qid_gt.get(qid, "").strip().lower() == "no":
                d["gt_no_n"] += 1
                d["gt_no_correct"] += int(correct)
        summary = {}
        for t, d in per_type.items():
            summary[t] = {
                "n": d["n"],
                "accuracy": d["correct"] / max(d["n"], 1),
                "mean_score": d["score_sum"] / max(d["n"], 1),
                "gt_no_recall": (d["gt_no_correct"] / d["gt_no_n"]) if d["gt_no_n"] else None,
            }
        result["per_eval"][Path(sp).parent.name] = summary

    # ---- text ----
    lines = [
        "TEST per-type breakdown (ActivityNet-QA official `type`)",
        "=" * 60,
        "Type distribution (8000 questions):",
    ]
    for t in sorted(type_count, key=lambda x: -type_count[x]):
        ex = type_samples[t][0] if type_samples[t] else ""
        tag = "Yes/No" if t == "3" else "open"
        lines.append(f"  type={t} [{tag}]: {type_count[t]:5d}   e.g. \"{ex[:55]}\"")
    for eval_name, summ in result["per_eval"].items():
        lines += ["", f"--- {eval_name} : per-type judge accuracy / mean score ---"]
        for t in sorted(summ, key=lambda x: -summ[x]["n"]):
            s = summ[t]
            tag = "Yes/No" if t == "3" else "open  "
            extra = ""
            if s["gt_no_recall"] is not None:
                extra = f" | GT=no recall={s['gt_no_recall']:.3f}"
            lines.append(
                f"  type={t} [{tag}] n={s['n']:5d}  acc={s['accuracy']:.3f}  "
                f"score={s['mean_score']:.2f}{extra}"
            )
    (out_dir / "test_per_type.txt").write_text("\n".join(lines))
    (out_dir / "test_per_type.json").write_text(json.dumps(result, indent=2))
    return result


def plot_per_type(test_result: dict, out_dir: Path):
    evals = list(test_result["per_eval"].keys())
    if not evals:
        return
    types = sorted(test_result["type_count"], key=lambda x: int(x))
    labels = [f"t{t}\n{'Y/N' if t=='3' else 'open'}" for t in types]
    x = range(len(types))
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.8 / max(len(evals), 1)
    for i, ev in enumerate(evals):
        summ = test_result["per_eval"][ev]
        accs = [summ.get(t, {}).get("accuracy", 0) for t in types]
        ax.bar([xi + i * w for xi in x], accs, width=w, label=ev)
    ax.set_xticks([xi + w * (len(evals) - 1) / 2 for xi in x])
    ax.set_xticklabels(labels)
    ax.set_ylabel("judge accuracy")
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_title("Per-type accuracy — type=3 (Yes/No) is the weak spot")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "per_type_accuracy.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def write_rebalance_plan(train_report: dict, out_dir: Path):
    disc = train_report["discriminative_subset"]
    yes, no = disc["yes"], disc["no"]
    lines = [
        "REBALANCE PLAN for the yes/no (discriminative) training subset",
        "=" * 60,
        f"current: yes={yes}, no={no}  (ratio {yes/max(no,1):.1f}:1)",
        "",
        "Option A — upsample/collect 'No' answers to reach 1:1",
        f"  need ~{yes - no} additional 'No'-target QA pairs",
        "  source ideas: mine ActivityNet-QA train_a (type=3, answer=no);",
        "  auto-negate existing yes pairs by swapping the queried attribute.",
        "",
        "Option B — downsample 'Yes' to match 'No' (cheap, lossy)",
        f"  keep {no} yes + {no} no = {2*no} discriminative pairs",
        "  risk: throws away {} yes pairs; subset becomes tiny.".format(yes - no),
        "",
        "Option C — keep data, fix at loss/eval:",
        "  - oversample no-pairs by class weight in the sampler",
        "  - add a small held-out yes/no val set to monitor GT=no recall",
        "  - at eval, calibrate the yes/no decision threshold",
        "",
        "Recommended: A (collect/synthesize No) + small balanced val set.",
    ]
    (out_dir / "rebalance_plan.txt").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_json", default="train_100k.json")
    ap.add_argument("--test_q", default="/root/autodl-tmp/Activitynet_Zero_Shot_QA/test_q.json")
    ap.add_argument("--test_a", default="/root/autodl-tmp/Activitynet_Zero_Shot_QA/test_a.json")
    ap.add_argument("--scored", nargs="*", default=[
        "outputs/eval_epoch2/activitynet.scored.jsonl",
        "outputs/eval_test_epoch2/activitynet.scored.jsonl",
    ])
    ap.add_argument("--output_dir", default="outputs/train_answer_analysis")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr = analyze_train(args.train_json, out_dir)
    te = analyze_test(args.test_q, args.test_a, args.scored, out_dir)
    plot_per_type(te, out_dir)
    write_rebalance_plan(tr, out_dir)
    print(f"Done -> {out_dir}")
    print((out_dir / "train_polarity.txt").read_text())
    print()
    print((out_dir / "test_per_type.txt").read_text())
    print()
    print((out_dir / "rebalance_plan.txt").read_text())


if __name__ == "__main__":
    main()
