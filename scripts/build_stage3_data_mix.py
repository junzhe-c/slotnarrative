#!/usr/bin/env python3
"""
Build the Stage-3 in-domain training mix: ActivityNet-QA train + Video-ChatGPT
(VI-100K), with yes/no balancing and short-answer biasing.

Why
---
The Stage-3 model is evaluated on ActivityNet-QA (short answers: one word /
a few words, with a large yes/no slice and the motion/spatial/temporal/color/
object/location/number type taxonomy). The current training data (VI-100K /
train_100k.json) is Video-ChatGPT-style LONG descriptive answers on the SAME
ActivityNet train videos. That is a train/eval FORMAT mismatch: the model
learns to be verbose and never sees the native short-answer / yes-no
distribution. This script produces an in-domain mix that aligns train with eval:

  * ActivityNet-QA train QA (short, native types, native yes/no) — the primary,
    eval-aligned signal. Same videos already on disk, so zero new video cost.
  * VI-100K kept as auxiliary description diversity, but down-weighted: capped
    in count and (optionally) filtered to its SHORTER answers so it stops
    dominating the format.
  * yes/no balanced to ~1:1 (ActivityNet-QA "yes" and "no" are imbalanced; an
    unbalanced prior directly costs Yes-No accuracy).

Output schema (one list, the format scripts/train_stage3_vqa.py expects):
    {"video_id": <str>, "q": <str>, "a": <str>, "source": <str>, "qtype": <str>}
`source`/`qtype` are extra metadata; the Stage-3 loader ignores unknown keys.

The Stage-3 loader looks up videos as "{video_id}.mp4" OR "v_{video_id}.mp4",
so ActivityNet-QA `video_name` ("v_XXXX") and a bare VI-100K id both resolve.

Usage
-----
    python scripts/build_stage3_data_mix.py \
        --vcg_json   train_100k.json \
        --anet_q     anetqa/train_q.json \
        --anet_a     anetqa/train_a.json \
        --out        train_mix_indomain.json \
        --vcg_max    32000 \
        --vcg_max_answer_words 20 \
        --yesno_balance

If your ActivityNet-QA train is a single merged file (each row has both the
question and the answer), pass it as --anet_q and omit --anet_a.

Then point Stage 3 at it:  data.train_annotation: train_mix_indomain.json
This is offline / pure-stdlib; it reads & writes JSON only, no model needed.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter


# --------------------------------------------------------------------------- #
#  Loading / normalization
# --------------------------------------------------------------------------- #

def _first(d, *keys, default=None):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return default


def load_vcg(path):
    """VI-100K / Video-ChatGPT: list of {video_id|id, q|question, a|answer}."""
    with open(path) as f:
        rows = json.load(f)
    out = []
    for r in rows:
        vid = _first(r, "video_id", "id", "video_name", "vid")
        q = _first(r, "q", "question")
        a = _first(r, "a", "answer")
        if not (vid and q and a):
            continue
        out.append({"video_id": str(vid), "q": str(q).strip(),
                    "a": str(a).strip(), "source": "vcg", "qtype": "caption"})
    return out


def load_anetqa(q_path, a_path=None):
    """ActivityNet-QA train. Official layout = two files joined on question_id:
        q: {video_name, question, question_id, type}
        a: {answer, type, question_id}
    Also accepts a single merged file (each row has question AND answer)."""
    with open(q_path) as f:
        q_rows = json.load(f)

    ans_by_qid = {}
    if a_path:
        with open(a_path) as f:
            for ar in json.load(f):
                qid = _first(ar, "question_id", "id")
                if qid is not None:
                    ans_by_qid[str(qid)] = ar

    out = []
    for qr in q_rows:
        vid = _first(qr, "video_name", "video_id", "id", "vid")
        q = _first(qr, "question", "q")
        qid = _first(qr, "question_id", "id")
        # answer: from merged row, else joined from a-file
        a = _first(qr, "answer", "a")
        ar = ans_by_qid.get(str(qid)) if qid is not None else None
        if a is None and ar is not None:
            a = _first(ar, "answer", "a")
        qtype = _first(qr, "type", default=None)
        if ar is not None and qtype is None:
            qtype = _first(ar, "type", default=None)
        if not (vid and q and a):
            continue
        out.append({"video_id": str(vid), "q": str(q).strip(),
                    "a": str(a).strip(), "source": "anetqa",
                    "qtype": str(qtype) if qtype is not None else "unknown"})
    return out


# --------------------------------------------------------------------------- #
#  Mixing helpers
# --------------------------------------------------------------------------- #

def is_yesno(ans):
    return ans.strip().lower().rstrip(".") in {"yes", "no"}


def answer_words(ans):
    return len(ans.split())


def balance_yesno(rows, rng):
    """Downsample the majority of {yes, no} so the two are 1:1. Non-yes/no rows
    pass through untouched."""
    yes = [r for r in rows if r["a"].strip().lower().rstrip(".") == "yes"]
    no = [r for r in rows if r["a"].strip().lower().rstrip(".") == "no"]
    other = [r for r in rows if not is_yesno(r["a"])]
    keep = min(len(yes), len(no))
    rng.shuffle(yes)
    rng.shuffle(no)
    return other + yes[:keep] + no[:keep]


def summarize(rows, tag):
    n = len(rows)
    by_src = Counter(r["source"] for r in rows)
    yn = Counter(r["a"].strip().lower().rstrip(".") for r in rows if is_yesno(r["a"]))
    n_yesno = sum(yn.values())
    lens = [answer_words(r["a"]) for r in rows]
    short = sum(1 for l in lens if l <= 3)
    by_type = Counter(r["qtype"] for r in rows if r["source"] == "anetqa")
    print(f"\n=== {tag}: {n} rows ===")
    print(f"  source        : {dict(by_src)}")
    print(f"  yes/no        : {n_yesno} ({100*n_yesno/max(n,1):.1f}%)  "
          f"yes={yn.get('yes',0)} no={yn.get('no',0)}")
    print(f"  ans<=3 words  : {short} ({100*short/max(n,1):.1f}%)  "
          f"mean_words={sum(lens)/max(n,1):.1f}  max={max(lens) if lens else 0}")
    if by_type:
        print(f"  anetqa qtype  : {dict(by_type.most_common())}")


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcg_json", required=True, help="VI-100K train_100k.json")
    ap.add_argument("--anet_q", required=True, help="ActivityNet-QA train questions (or merged q+a)")
    ap.add_argument("--anet_a", default=None, help="ActivityNet-QA train answers (omit if merged)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vcg_max", type=int, default=32000,
                    help="cap on VI-100K rows kept (after answer-word filter). "
                         "Keeps ANet-QA from being drowned. -1 = keep all.")
    ap.add_argument("--vcg_max_answer_words", type=int, default=-1,
                    help="drop VI-100K rows whose answer exceeds this many words "
                         "(bias toward short). -1 = no filter.")
    ap.add_argument("--yesno_balance", action="store_true",
                    help="downsample majority of yes/no to 1:1 (over the WHOLE mix)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    vcg = load_vcg(args.vcg_json)
    anet = load_anetqa(args.anet_q, args.anet_a)
    summarize(vcg, "VI-100K (raw)")
    summarize(anet, "ActivityNet-QA train (raw)")

    # VI-100K: optional short-answer filter, then cap.
    if args.vcg_max_answer_words >= 0:
        vcg = [r for r in vcg if answer_words(r["a"]) <= args.vcg_max_answer_words]
    rng.shuffle(vcg)
    if args.vcg_max >= 0:
        vcg = vcg[: args.vcg_max]

    mix = anet + vcg
    if args.yesno_balance:
        mix = balance_yesno(mix, rng)
    rng.shuffle(mix)

    summarize(mix, "FINAL MIX")

    with open(args.out, "w") as f:
        json.dump(mix, f)
    print(f"\nWrote {len(mix)} rows -> {args.out}")
    print("Set in stage3 config:  data.train_annotation: " + args.out)


if __name__ == "__main__":
    main()
