"""
Evaluate SlotNarrative Stage 3 on multi-choice video QA benchmarks:
    MVBench, NExT-QA (mc), Video-MME, Video-MME-v2

Self-contained implementation that reads HuggingFace datasets directly
(OpenGVLab/MVBench, lmms-lab/Video-MME, lmms-lab/NExT-QA, etc.) without
depending on the full lmms-eval framework.

For each sample:
    1. Load video (local file identified by video_id)
    2. Format multi-choice prompt: "Question\nA. ...\nB. ...\n..."
    3. model.generate_answer(...) → text output
    4. Extract letter answer (A/B/C/D/...) via regex
    5. Compare to ground-truth letter

Usage:
    python scripts/eval_lmms_bench.py \
        --config configs/stage3_vqa_test.yaml \
        --stage2_checkpoint outputs/stage2_step4/best-ari.ckpt \
        --benchmark mvbench \
        --video_dir /path/to/mvbench_videos \
        --output_file outputs/eval_mvbench_test.jsonl \
        --num_samples 50

Supported --benchmark values:
    mvbench         # OpenGVLab/MVBench on HF
    nextqa_mc       # lmms-lab/NExTQA on HF
    videomme        # lmms-lab/Video-MME on HF
    videomme_v2     # lmms-lab/Video-MME-v2 (once released)
    local           # user-provided JSONL with standard schema
"""
import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from tqdm import tqdm

from scripts.train_stage3_vqa import Stage3VQAModule
from data.video_chatgpt_dataset import load_video
from utils.config import load_config


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)


# -------------------------------------------------------------------- #
#  Dataset loaders — return a list of standard dict:
#     { "id", "video_name", "question", "options" (list of str),
#       "correct_letter" ("A".."D"), "task_type" (optional) }
# -------------------------------------------------------------------- #

def load_mvbench(data_split: str = "test", num_samples: Optional[int] = None):
    """
    MVBench has 20 task-type subsets on HF (OpenGVLab/MVBench).
    Each subset has: video, question, candidates (list), answer (str).
    We load ALL subsets and flatten.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise RuntimeError(
            "`datasets` library required. Install with `pip install datasets`"
        )

    # These are the 20 MVBench task configs
    mvbench_tasks = [
        "action_sequence", "action_prediction", "action_antonym",
        "fine_grained_action", "unexpected_action", "object_existence",
        "object_interaction", "object_shuffle", "moving_direction",
        "action_localization", "scene_transition", "action_count",
        "moving_count", "moving_attribute", "state_change",
        "fine_grained_pose", "character_order", "egocentric_navigation",
        "episodic_reasoning", "counterfactual_inference",
    ]

    samples = []
    for task in mvbench_tasks:
        try:
            ds = load_dataset("OpenGVLab/MVBench", task, split=data_split)
        except Exception as e:
            logging.warning(f"Skipped MVBench task {task}: {e}")
            continue
        for i, ex in enumerate(ds):
            opts = ex.get("candidates", [])
            if not isinstance(opts, list) or len(opts) == 0:
                continue
            gt = ex.get("answer", "")
            # Find the letter corresponding to the correct answer text
            try:
                correct_idx = opts.index(gt)
            except ValueError:
                # Sometimes `answer` is already a letter
                if len(gt) == 1 and gt.upper() in "ABCDEFGH":
                    correct_idx = ord(gt.upper()) - ord("A")
                else:
                    continue
            samples.append({
                "id": f"{task}_{i}",
                "video_name": ex.get("video", "") or ex.get("video_name", ""),
                "question": ex["question"],
                "options": opts,
                "correct_letter": chr(ord("A") + correct_idx),
                "task_type": task,
            })
    if num_samples is not None:
        samples = samples[:num_samples]
    return samples


def load_nextqa_mc(data_split: str = "test", num_samples: Optional[int] = None):
    """NExT-QA multi-choice (lmms-lab/NExTQA, or you can use a local JSON)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("lmms-lab/NExTQA", split=data_split)
    except Exception as e:
        raise RuntimeError(f"Can't load NExT-QA: {e}")
    samples = []
    for i, ex in enumerate(ds):
        # Typical schema: video_id, question, a0..a4, answer (int 0..4)
        opts = []
        for k in ("a0", "a1", "a2", "a3", "a4"):
            if k in ex and ex[k] is not None:
                opts.append(ex[k])
        if len(opts) < 2:
            continue
        gt_idx = ex.get("answer", 0)
        samples.append({
            "id": str(ex.get("qid", i)),
            "video_name": ex.get("video", ex.get("video_id", "")),
            "question": ex["question"],
            "options": opts,
            "correct_letter": chr(ord("A") + int(gt_idx)),
            "task_type": ex.get("type", ""),
        })
    if num_samples is not None:
        samples = samples[:num_samples]
    return samples


def load_videomme(data_split: str = "test", num_samples: Optional[int] = None):
    """Video-MME (lmms-lab/Video-MME)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("lmms-lab/Video-MME", split=data_split)
    except Exception as e:
        raise RuntimeError(f"Can't load Video-MME: {e}")
    samples = []
    for i, ex in enumerate(ds):
        opts = ex.get("options", [])
        if not isinstance(opts, list) or len(opts) != 4:
            continue
        # Video-MME answer is typically the letter (e.g. "A")
        ans = ex.get("answer", "A")
        samples.append({
            "id": ex.get("question_id", str(i)),
            "video_name": ex.get("videoID", ex.get("video_id", "")),
            "question": ex["question"],
            "options": opts,
            "correct_letter": ans[0].upper() if len(ans) else "A",
            "task_type": ex.get("task_type", ""),
            "duration": ex.get("duration", ""),
        })
    if num_samples is not None:
        samples = samples[:num_samples]
    return samples


def load_local_jsonl(qa_file: str, num_samples: Optional[int] = None):
    """
    Load from a local JSONL file with standard schema:
        {"id", "video_name", "question", "options" (list), "correct_letter"}
    """
    samples = []
    with open(qa_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    if num_samples is not None:
        samples = samples[:num_samples]
    return samples


BENCHMARK_LOADERS = {
    "mvbench": load_mvbench,
    "nextqa_mc": load_nextqa_mc,
    "videomme": load_videomme,
    "videomme_v2": load_videomme,  # alias; swap dataset path if HF adds v2
    "local": load_local_jsonl,
}


# -------------------------------------------------------------------- #
#  Prompt formatting + answer parsing
# -------------------------------------------------------------------- #

def format_mc_prompt(question: str, options: List[str]) -> str:
    """Standard multi-choice prompt shared by most benchmarks."""
    letters = "ABCDEFGHIJ"[:len(options)]
    opt_str = "\n".join(f"{L}. {o}" for L, o in zip(letters, options))
    return (
        f"{question}\n"
        f"{opt_str}\n\n"
        f"Answer with the letter of the correct option only."
    )


_LETTER_PATTERNS = [
    re.compile(r"\b([A-J])[\.\):\s]"),
    re.compile(r"^([A-J])\b"),
    re.compile(r"answer\s*(?:is|:)\s*([A-J])", re.IGNORECASE),
    re.compile(r"\(([A-J])\)"),
    re.compile(r"\b([A-J])\b"),
]


def extract_letter(text: str, num_options: int) -> str:
    """
    Pull a single letter (A..) from a free-form model response.
    Returns "" if nothing matches.
    """
    valid = set("ABCDEFGHIJ"[:num_options])
    text = text.strip()
    for pat in _LETTER_PATTERNS:
        m = pat.search(text)
        if m and m.group(1).upper() in valid:
            return m.group(1).upper()
    # Last resort: first char if it's a valid letter
    if text and text[0].upper() in valid:
        return text[0].upper()
    return ""


# -------------------------------------------------------------------- #
#  Main
# -------------------------------------------------------------------- #

def resolve_video_path(video_dir: Path, video_name: str,
                       extensions: List[str]) -> Optional[Path]:
    """Search for video file with flexible name matching."""
    # Already a full path?
    p = Path(video_name)
    if p.is_absolute() and p.exists():
        return p

    stem = Path(video_name).stem if "." in video_name else video_name
    for ext in extensions:
        for candidate in (video_name, stem, f"v_{stem}", f"video_{stem}"):
            path = video_dir / f"{candidate}{ext}"
            if path.exists():
                return path
            path = video_dir / candidate
            if path.exists() and path.suffix:
                return path
    return None


def build_model(args) -> Stage3VQAModule:
    """Instantiate Stage3VQAModule and load Stage-2 weights."""
    logging.info(f"Loading config: {args.config}")
    cfg = load_config(args.config)
    stage2_cfg = {
        k: cfg.get(k) for k in
        ["model", "observation", "trajectory_encoder", "presence", "memory"]
    }

    module = Stage3VQAModule(cfg, stage2_config=stage2_cfg)

    logging.info(f"Loading Stage-2 checkpoint: {args.stage2_checkpoint}")
    ckpt = torch.load(args.stage2_checkpoint, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)

    rename_map = {
        "model.": "vqa_model.visual_encoder.",
        "trajectory_encoder.": "vqa_model.trajectory_encoder.",
        "presence_estimator.": "vqa_model.presence_estimator.",
        "memory.": "vqa_model.memory.",
    }
    renamed = {}
    for k, v in state_dict.items():
        new_k = k
        for old_p, new_p in rename_map.items():
            if k.startswith(old_p):
                new_k = new_p + k[len(old_p):]
                break
        renamed[new_k] = v

    missing, unexpected = module.load_state_dict(renamed, strict=False)
    s2_missing = [m for m in missing if m.startswith("vqa_model.")
                  and not m.startswith("vqa_model.projector.")]
    logging.info(
        f"  Stage-2 load: {len(s2_missing)} stage2-relevant missing, "
        f"{len(unexpected)} unexpected"
    )

    if args.stage3_checkpoint:
        logging.info(f"Loading Stage-3 checkpoint: {args.stage3_checkpoint}")
        s3 = torch.load(args.stage3_checkpoint, map_location="cpu")
        s3_sd = s3.get("state_dict", s3)
        m, u = module.load_state_dict(s3_sd, strict=False)
        logging.info(f"  Stage-3 load: missing={len(m)}, unexpected={len(u)}")

    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage2_checkpoint", required=True)
    parser.add_argument("--benchmark", required=True,
                        choices=list(BENCHMARK_LOADERS.keys()))
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--qa_file", default=None,
                        help="Required for --benchmark local")
    parser.add_argument("--stage3_checkpoint", default=None)
    parser.add_argument("--data_split", default="test",
                        help="HF split (test / val / validation)")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--num_frames", type=int, default=100)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--max_new_tokens", type=int, default=16,
                        help="MC answers are short; 16 tokens is plenty")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--video_extensions", nargs="+",
        default=[".mp4", ".avi", ".mkv", ".webm", ".mov"],
    )
    args = parser.parse_args()

    # ---- Load samples ----
    logging.info(f"Loading {args.benchmark}")
    if args.benchmark == "local":
        assert args.qa_file, "--qa_file required for --benchmark local"
        samples = load_local_jsonl(args.qa_file, args.num_samples)
    else:
        loader = BENCHMARK_LOADERS[args.benchmark]
        samples = loader(data_split=args.data_split, num_samples=args.num_samples)
    logging.info(f"Got {len(samples)} samples")

    # ---- Build model ----
    module = build_model(args)
    device = torch.device(args.device)
    module = module.to(device).eval()

    # ---- Run inference ----
    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    video_dir = Path(args.video_dir)
    n_correct = 0
    n_scored = 0
    n_missing = 0
    n_error = 0
    per_type = {}  # task_type → [correct, total]

    with open(out_path, "w") as fout:
        for ex in tqdm(samples, desc=f"eval-{args.benchmark}"):
            vpath = resolve_video_path(
                video_dir, ex["video_name"], args.video_extensions
            )
            if vpath is None:
                n_missing += 1
                continue

            try:
                frames_np = load_video(
                    str(vpath), num_frames=args.num_frames,
                    image_size=args.image_size,
                )
                frames = torch.from_numpy(frames_np).float()
                if frames.max() > 1.5:
                    frames = frames / 255.0
                frames = frames.permute(0, 3, 1, 2).contiguous()
                frames = (frames - 0.5) / 0.5
                frames = frames.unsqueeze(0).to(device)

                prompt = format_mc_prompt(ex["question"], ex["options"])
                with torch.inference_mode():
                    pred_raw = module.generate_answer(
                        frames=frames,
                        questions=[prompt],
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                    )[0]
            except Exception as e:
                logging.warning(f"Sample {ex['id']}: {e}")
                n_error += 1
                continue

            pred_letter = extract_letter(pred_raw, len(ex["options"]))
            gt_letter = ex["correct_letter"]
            correct = pred_letter == gt_letter
            n_correct += int(correct)
            n_scored += 1

            tt = ex.get("task_type", "")
            per_type.setdefault(tt, [0, 0])
            per_type[tt][0] += int(correct)
            per_type[tt][1] += 1

            fout.write(json.dumps({
                "id": ex["id"],
                "video_name": ex["video_name"],
                "task_type": tt,
                "question": ex["question"],
                "options": ex["options"],
                "correct_letter": gt_letter,
                "pred_raw": pred_raw,
                "pred_letter": pred_letter,
                "correct": correct,
            }) + "\n")
            fout.flush()

    # ---- Summary ----
    logging.info(f"\n{'='*60}")
    logging.info(f"BENCHMARK: {args.benchmark}")
    logging.info(f"{'='*60}")
    logging.info(f"Scored {n_scored} samples, missing video {n_missing}, errors {n_error}")
    if n_scored > 0:
        acc = n_correct / n_scored
        logging.info(f"Overall accuracy: {acc:.4f} ({n_correct}/{n_scored})")

    if len(per_type) > 1:
        logging.info(f"\nPer-task-type accuracy:")
        for tt, (c, t) in sorted(per_type.items()):
            if t > 0:
                logging.info(f"  {tt:40s}  {c/t:.4f}  ({c}/{t})")

    # Write summary JSON next to output file
    summary = {
        "benchmark": args.benchmark,
        "num_scored": n_scored,
        "num_missing": n_missing,
        "num_error": n_error,
        "overall_accuracy": (n_correct / n_scored) if n_scored else 0.0,
        "per_task_type": {tt: {"correct": c, "total": t,
                               "accuracy": (c / t if t else 0.0)}
                          for tt, (c, t) in per_type.items()},
    }
    summary_path = out_path.with_suffix(".summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logging.info(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()