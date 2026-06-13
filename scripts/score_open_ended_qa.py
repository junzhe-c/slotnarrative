"""
GPT judge scoring for open-ended VideoQA (MSVD-QA, MSRVTT-QA, ActivityNet-QA).

Follows the Video-ChatGPT / Video-LLaVA evaluation protocol:
    - Prompt GPT-3.5-turbo (or any OpenAI-compatible endpoint) with the
      question, ground-truth answer, and predicted answer.
    - Request a strict JSON output: {"pred": "yes"/"no", "score": 0..5}.
    - Aggregate:
        accuracy = mean(pred == "yes")
        score    = mean(score)

Input:
    A JSONL from eval_videollava_qa.py. Each line must have:
        {question, gt_answer, pred_answer, question_id, video_name}

Output:
    - <input>.scored.jsonl : per-sample judge output
    - <input>.summary.json : {accuracy, score, num_scored, num_failed}

Usage:
    export OPENAI_API_KEY=replace_with_your_api_key
    export OPENAI_BASE_URL=https://openrouter.ai/api/v1
    python scripts/score_open_ended_qa.py \
        --input outputs/eval_epoch2/activitynet.jsonl \
        --output outputs/eval_epoch2/activitynet.scored.jsonl \
        --model gpt-3.5-turbo \
        --concurrent 20

Optional (non-OpenAI endpoint, e.g. local vLLM / Azure):
    export OPENAI_API_KEY=dummy
    export OPENAI_BASE_URL=http://localhost:8000/v1
    python scripts/score_open_ended_qa.py --input ... --output ... \
        --model your-local-model
"""
import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# -------------------------------------------------------------------- #
#  Prompt (Video-ChatGPT / Video-LLaVA official wording)
# -------------------------------------------------------------------- #

SYSTEM_PROMPT = (
    "You are an intelligent chatbot designed for evaluating the correctness "
    "of generative outputs for question-answer pairs. "
    "Your task is to compare the predicted answer with the correct answer "
    "and determine if they match meaningfully. Here's how you can accomplish "
    "the task:"
    "\n"
    "------"
    "\n##INSTRUCTIONS: \n"
    "- Focus on the meaningful match between the predicted answer and the "
    "correct answer.\n"
    "- Consider synonyms or paraphrases as valid matches.\n"
    "- Evaluate the correctness of the prediction compared to the answer."
)

USER_PROMPT_TEMPLATE = (
    "Please evaluate the following video-based question-answer pair:\n\n"
    "Question: {question}\n"
    "Correct Answer: {answer}\n"
    "Predicted Answer: {pred}\n\n"
    "Provide your evaluation only as a yes/no and score where the score is "
    "an integer value between 0 and 5, with 5 indicating the highest "
    "meaningful match. "
    "Please generate the response in the form of a Python dictionary string "
    "with keys 'pred' and 'score', where value of 'pred' is a string of "
    "'yes' or 'no' and value of 'score' is in INTEGER, not STRING.\n"
    "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the "
    "Python dictionary string. "
    "For example, your response should look like this: "
    "{{'pred': 'yes', 'score': 4}}."
)


# -------------------------------------------------------------------- #
#  GPT judge
# -------------------------------------------------------------------- #

def parse_response(text: str) -> Optional[Dict]:
    """
    Parse a {'pred': 'yes'/'no', 'score': int} dict from model output.
    Robust to minor formatting variations.
    """
    text = text.strip()
    # Try direct Python-style eval first (GPT often returns single quotes).
    try:
        import ast
        parsed = ast.literal_eval(text)
        if isinstance(parsed, dict) and "pred" in parsed and "score" in parsed:
            pred = str(parsed["pred"]).strip().lower()
            score = int(parsed["score"])
            if pred in {"yes", "no"} and 0 <= score <= 5:
                return {"pred": pred, "score": score}
    except (ValueError, SyntaxError, TypeError, OverflowError):
        pass
    # Try JSON parse (double quotes).
    try:
        parsed = json.loads(text)
        if "pred" in parsed and "score" in parsed:
            pred = str(parsed["pred"]).strip().lower()
            score = int(parsed["score"])
            if pred in {"yes", "no"} and 0 <= score <= 5:
                return {"pred": pred, "score": score}
    except (ValueError, TypeError, OverflowError, json.JSONDecodeError):
        pass
    # Last resort: regex
    import re
    pred_m = re.search(r"['\"]pred['\"]\s*:\s*['\"](yes|no)['\"]", text, re.I)
    score_m = re.search(r"['\"]score['\"]\s*:\s*(\d)", text)
    if pred_m and score_m:
        score = int(score_m.group(1))
        if 0 <= score <= 5:
            return {"pred": pred_m.group(1).lower(), "score": score}
    return None


def judge_one(client, model: str, sample: Dict,
              max_retries: int = 3) -> Dict:
    """Call GPT judge on one (question, gt, pred) triple."""
    user_prompt = USER_PROMPT_TEMPLATE.format(
        question=sample["question"],
        answer=sample["gt_answer"],
        pred=sample["pred_answer"],
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=64,
            )
            text = resp.choices[0].message.content
            parsed = parse_response(text)
            if parsed is not None:
                return {
                    **sample,
                    "judge_pred": parsed["pred"],
                    "judge_score": parsed["score"],
                    "judge_raw": text,
                }
            last_err = f"Could not parse: {text!r}"
        except Exception as e:
            last_err = str(e)
            time.sleep(2 ** attempt)  # exponential backoff

    return {
        **sample,
        "judge_pred": None,
        "judge_score": None,
        "judge_raw": None,
        "error": last_err,
    }


# -------------------------------------------------------------------- #
#  Main
# -------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Score open-ended VideoQA predictions with a GPT judge."
    )
    parser.add_argument("--input", required=True,
                        help="Input JSONL from eval_videollava_qa.py")
    parser.add_argument("--output", required=True,
                        help="Output JSONL with per-sample judge verdict")
    parser.add_argument("--model", default="gpt-3.5-turbo")
    parser.add_argument("--concurrent", type=int, default=20,
                        help="Parallel API calls (respect rate limits)")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Skip samples already in --output")
    args = parser.parse_args()

    # ---- OpenAI client ----
    try:
        from openai import OpenAI
    except ImportError:
        raise RuntimeError(
            "`openai>=1.0` required. Install with `pip install openai`"
        )

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY env var")
    base_url = os.environ.get("OPENAI_BASE_URL")
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url \
        else OpenAI(api_key=api_key)

    # ---- Load input ----
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    samples = []
    with open(in_path) as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if args.max_samples:
        samples = samples[:args.max_samples]
    expected_ids = {str(s.get("question_id")) for s in samples}
    logging.info(f"Loaded {len(samples)} samples from {in_path}")

    # ---- Resume support ----
    done_ids = set()
    if args.resume and out_path.exists():
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    if d.get("judge_pred") is not None:
                        done_ids.add(str(d["question_id"]))
        logging.info(f"Resuming — skipping {len(done_ids)} already-judged samples")
        samples = [s for s in samples
                   if str(s.get("question_id")) not in done_ids]

    # ---- Run parallel scoring ----
    write_mode = "a" if args.resume else "w"
    results = []
    with open(out_path, write_mode) as fout, \
         ThreadPoolExecutor(max_workers=args.concurrent) as ex:
        futures = {
            ex.submit(judge_one, client, args.model, s): s for s in samples
        }
        done = 0
        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            fout.write(json.dumps(r) + "\n")
            fout.flush()
            done += 1
            if done % 50 == 0:
                logging.info(f"Scored {done}/{len(samples)}")

    # ---- Aggregate ----
    # Re-read full output (including resumed) for true summary
    all_results_raw = []
    with open(out_path) as f:
        for line in f:
            if line.strip():
                all_results_raw.append(json.loads(line))

    # Resume can legitimately append a successful retry after an older failed
    # row. Summarize the latest row per question_id so failures/duplicates do
    # not count twice.
    by_qid = {}
    for row in all_results_raw:
        qid = str(row.get("question_id"))
        if not args.resume and qid in by_qid:
            raise RuntimeError(f"Duplicate question_id in score output: {qid}")
        by_qid[qid] = row
    all_results = list(by_qid.values())

    missing = expected_ids - set(by_qid)
    extra = set(by_qid) - expected_ids
    if missing:
        raise RuntimeError(
            f"Score output is missing {len(missing)} expected samples."
        )
    if extra:
        raise RuntimeError(
            f"Score output contains {len(extra)} samples not present in the input."
        )

    n_total = len(all_results)
    n_valid = sum(1 for r in all_results if r.get("judge_pred") is not None)
    n_yes = sum(1 for r in all_results if r.get("judge_pred") == "yes")
    scores = [r["judge_score"] for r in all_results
              if r.get("judge_score") is not None]

    accuracy = (n_yes / n_valid) if n_valid > 0 else 0.0
    mean_score = (sum(scores) / len(scores)) if scores else 0.0

    # Per-question-type (for ActivityNet-QA which has 'type' or 'answer_type')
    per_type = {}
    for r in all_results:
        if r.get("judge_pred") is None:
            continue
        # Pull answer_type from nested structure if present
        tt = r.get("answer_type")
        if tt is None:
            tt = r.get("type")
        tt = "all" if tt is None else str(tt)
        d = per_type.setdefault(tt, {"yes": 0, "total": 0, "scores": []})
        d["total"] += 1
        if r["judge_pred"] == "yes":
            d["yes"] += 1
        if r.get("judge_score") is not None:
            d["scores"].append(r["judge_score"])

    summary = {
        "input": str(in_path),
        "output": str(out_path),
        "judge_model": args.model,
        "num_total": n_total,
        "num_scored_valid": n_valid,
        "num_failed": n_total - n_valid,
        "accuracy": accuracy,
        "score": mean_score,
        "per_type": {
            tt: {
                "accuracy": d["yes"] / d["total"] if d["total"] else 0.0,
                "score": sum(d["scores"]) / len(d["scores"]) if d["scores"] else 0.0,
                "num": d["total"],
            }
            for tt, d in per_type.items()
        },
    }
    summary_path = out_path.with_suffix(".summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logging.info("=" * 60)
    logging.info(f"JUDGE MODEL: {args.model}")
    logging.info(f"Total: {n_total}, Valid: {n_valid}, Failed: {n_total - n_valid}")
    logging.info(f"Accuracy: {accuracy:.4f}")
    logging.info(f"Score:    {mean_score:.4f}")
    if len(per_type) > 1:
        logging.info("\nPer question-type:")
        for tt, d in per_type.items():
            logging.info(f"  {tt:20s}  acc={d['accuracy']:.4f}  "
                         f"score={d['score']:.4f}  (n={d['total']})")
    logging.info(f"\nSummary written to {summary_path}")


if __name__ == "__main__":
    main()
