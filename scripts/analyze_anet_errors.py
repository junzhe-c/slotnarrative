"""
ActivityNet-QA error analysis for SlotNarrative Stage-3 eval.

Joins scored predictions (judge_pred / judge_score) with the official
test_a.json `type` field and produces a detailed breakdown to localize where
accuracy is lost:

  - per answer-type accuracy / score / count
  - yes-no question analysis (judge says correct vs pred string)
  - "no information / cannot determine" refusal rate
  - answer length distribution (verbosity vs short GT)
  - frequent failure patterns

ActivityNet-QA type codes (official taxonomy):
  0 Motion, 1 Spatial, 2 Temporal, 3 Yes/No,
  4 Color, 5 Object, 6 Location, 7 Number, 8 Other
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

TYPE_NAMES = {
    0: "Motion", 1: "Spatial", 2: "Temporal", 3: "Yes/No",
    4: "Color", 5: "Object", 6: "Location", 7: "Number", 8: "Other",
}

REFUSAL_PATTERNS = [
    "does not provide", "no information", "cannot determine", "cannot be determined",
    "not possible to determine", "not specified", "unclear", "i cannot",
    "it is not clear", "there is no", "not mentioned", "not enough information",
    "impossible to", "no indication", "not shown", "not visible",
]


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_types(test_a_path):
    raw = json.load(open(test_a_path))
    types = {}
    gts = {}
    for ex in raw:
        qid = str(ex.get("question_id"))
        types[qid] = int(ex.get("type", -1))
        gts[qid] = str(ex.get("answer", "")).strip().lower()
    return types, gts


def is_refusal(pred):
    p = pred.lower()
    return any(pat in p for pat in REFUSAL_PATTERNS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", required=True)
    ap.add_argument("--test_a", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = load_jsonl(args.scored)
    types, gts = load_types(args.test_a)

    # ---- Per-type aggregation ----
    per_type = defaultdict(lambda: {"yes": 0, "total": 0, "scores": []})
    refusals = {"yes": 0, "total": 0}  # judge yes-rate among refusals
    refusal_count = 0
    yn_pred_dist = defaultdict(int)  # for yes/no questions, distribution of pred starting word
    yn_correct_by_gt = defaultdict(lambda: {"yes": 0, "total": 0})  # gt 'yes'/'no'
    pred_lengths = []
    score_hist = defaultdict(int)

    missing_type = 0
    for r in rows:
        if r.get("judge_pred") is None:
            continue
        qid = str(r["question_id"])
        t = types.get(qid, -1)
        if t == -1:
            missing_type += 1
        tname = TYPE_NAMES.get(t, f"unknown({t})")
        correct = 1 if r["judge_pred"] == "yes" else 0
        d = per_type[tname]
        d["total"] += 1
        d["yes"] += correct
        if r.get("judge_score") is not None:
            d["scores"].append(r["judge_score"])
            score_hist[r["judge_score"]] += 1

        pred = r.get("pred_answer", "") or ""
        pred_lengths.append(len(pred.split()))

        if is_refusal(pred):
            refusal_count += 1
            refusals["total"] += 1
            refusals["yes"] += correct

        # Yes/No question deep dive
        if t == 3:
            gt = gts.get(qid, "")
            # what did the model actually say (first word heuristic)
            pl = pred.strip().lower()
            if pl.startswith("yes"):
                pw = "yes"
            elif pl.startswith("no"):
                pw = "no"
            else:
                pw = "other"
            yn_pred_dist[pw] += 1
            g = yn_correct_by_gt[gt]
            g["total"] += 1
            g["yes"] += correct

    # ---- Print report ----
    lines = []

    def out(s=""):
        lines.append(s)
        print(s)

    n_valid = sum(d["total"] for d in per_type.values())
    n_yes = sum(d["yes"] for d in per_type.values())
    out("=" * 70)
    out(f"ActivityNet-QA error analysis: {args.scored}")
    out(f"Total scored valid: {n_valid}   Overall accuracy: {n_yes / n_valid:.4f}")
    out(f"Missing type (qid not in test_a): {missing_type}")
    out("=" * 70)

    out("\n--- Per answer-type ---")
    out(f"{'type':<12}{'n':>7}{'acc':>9}{'score':>9}{'share':>9}")
    # sort by count desc
    for tname, d in sorted(per_type.items(), key=lambda kv: -kv[1]["total"]):
        acc = d["yes"] / d["total"] if d["total"] else 0
        sc = sum(d["scores"]) / len(d["scores"]) if d["scores"] else 0
        share = d["total"] / n_valid
        out(f"{tname:<12}{d['total']:>7}{acc:>9.4f}{sc:>9.3f}{share:>9.3f}")

    out("\n--- Yes/No questions deep dive (type 3) ---")
    yn_total = sum(g["total"] for g in yn_correct_by_gt.values())
    out(f"Yes/No total: {yn_total}")
    out(f"Model pred first-word dist: {dict(yn_pred_dist)}")
    for gt, g in sorted(yn_correct_by_gt.items()):
        acc = g["yes"] / g["total"] if g["total"] else 0
        out(f"  GT='{gt}'  n={g['total']:>5}  judged_correct_acc={acc:.4f}")

    out("\n--- Refusal / 'no information' answers ---")
    out(f"Refusal-like answers: {refusal_count}/{n_valid} = {refusal_count / n_valid:.4f}")
    if refusals["total"]:
        out(f"  Accuracy among refusals: {refusals['yes'] / refusals['total']:.4f}")

    out("\n--- Pred answer length (words) ---")
    pred_lengths.sort()
    import statistics
    out(f"  mean={statistics.mean(pred_lengths):.1f}  median={statistics.median(pred_lengths)}"
        f"  p90={pred_lengths[int(0.9 * len(pred_lengths))]}  max={pred_lengths[-1]}")
    short = sum(1 for l in pred_lengths if l <= 3)
    out(f"  pred <=3 words: {short}/{len(pred_lengths)} = {short / len(pred_lengths):.4f}")

    out("\n--- Judge score histogram (0..5) ---")
    for s in range(6):
        c = score_hist.get(s, 0)
        out(f"  score={s}: {c:>6}  {c / n_valid * 100:5.1f}%  {'#' * int(c / n_valid * 100)}")

    if args.out:
        Path(args.out).write_text("\n".join(lines))
        print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
