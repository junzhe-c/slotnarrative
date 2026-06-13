"""
Evaluate SlotNarrative Stage 3 on open-ended VideoQA benchmarks:
    MSVD-QA, MSRVTT-QA, ActivityNet-QA

Follows the Video-LLaVA evaluation protocol (PKU-YuanGroup/Video-LLaVA).
Format: per-sample JSON with {video_name, question, answer, ...}.

Workflow:
    1. Build Stage3VQAModule and load weights (see checkpoint options below)
    2. Iterate over eval samples → model.generate_answer(...) → pred string
    3. Dump {question_id, question, gt_answer, pred_answer} per line
    4. (Optional) Offload the JSONL to a separate GPT/OpenAI-compatible judge
       script for scoring.  This script does NOT call any external LLM; scoring
       can be done afterwards with Video-LLaVA's `eval_gpt_review_*.py`.

Usage:
    # Pipeline test with random projector/LoRA (sanity check only — DO NOT trust the numbers)
    python scripts/eval_videollava_qa.py \\
        --config configs/stage3_vqa.yaml \\
        --stage2_checkpoint ./outputs/stage2_real_8chunk/checkpoints/best.ckpt \\
        --dataset activitynet \\
        --qa_file /path/to/ActivityNet-QA/test_q.json \\
        --video_dir /path/to/ActivityNet-QA/videos \\
        --output_file outputs/eval_anetqa_test.jsonl \\
        --num_samples 20

    # Full eval after Stage-3 training (Stage-3 ckpt already contains frozen encoder)
    python scripts/eval_videollava_qa.py \\
        --config configs/stage3_vqa.yaml \\
        --stage3_checkpoint ./outputs/stage3_vqa_m11_s8/checkpoints/last.ckpt \\
        --dataset activitynet \\
        --qa_file /root/autodl-tmp/Activitynet_Zero_Shot_QA/test_q.json \\
        --video_dir /root/autodl-tmp/Activitynet_Zero_Shot_QA/all_test \\
        --output_file outputs/eval_anetqa.jsonl

    # 2-GPU data parallel (see msvd.sh): shard 0/2 on GPU0, shard 1/2 on GPU1
    CUDA_VISIBLE_DEVICES=0 python scripts/eval_videollava_qa.py ... \\
        --device cuda:0 --shard_id 0 --num_shards 2 --batch_size 2 \\
        --output_file outputs/eval_shard0.jsonl
"""
import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from tqdm import tqdm

from scripts.train_stage3_vqa import Stage3VQAModule
from data.video_chatgpt_dataset import load_video
from data.video_chatgpt_dataset import compute_scene_cut_mask
from utils.config import load_config


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)


# -------------------------------------------------------------------- #
#  Dataset adapters (one per benchmark format)
# -------------------------------------------------------------------- #

def _load_json_or_jsonl(path: str) -> List[Dict]:
    """Auto-detect JSON list vs JSONL-per-line format."""
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in p.open() if line.strip()]
    raw = json.load(p.open())
    # Could be a list or a dict containing a list
    if isinstance(raw, list):
        return raw
    for key in ("questions", "data", "samples", "annotations"):
        if key in raw and isinstance(raw[key], list):
            return raw[key]
    raise ValueError(f"Cannot find sample list in {path}")


def load_msvd_qa(qa_file: str) -> List[Dict]:
    """
    MSVD-QA loader. Supports JSONL or JSON. Schema fields that may appear:
        video_name / video_id / video
        question / q
        answer / a
        question_id / qid
    Video files are typically .avi (e.g., Mv5eyl5kdJI_58_64.avi).
    """
    raw = _load_json_or_jsonl(qa_file)
    out = []
    for i, ex in enumerate(raw):
        vn = (ex.get("video_name") or ex.get("video_id")
              or ex.get("video") or ex.get("vid"))
        if vn is None:
            raise ValueError(f"Sample {i}: no video identifier. Keys: {list(ex.keys())}")
        out.append({
            "id": str(ex.get("question_id") or ex.get("qid") or i),
            "video_name": str(vn),
            "question": ex.get("question") or ex.get("q", ""),
            "gt_answer": str(ex.get("answer") or ex.get("a", "")),
        })
    return out


def load_msrvtt_qa(qa_file: str) -> List[Dict]:
    """
    MSRVTT-QA loader. Supports:
      - JSONL (msrvtt_qa/test.jsonl): {"answer", "question", "video_id", "answer_type"}
      - Video-ChatGPT JSON list
    video_id is like 'video7010' → videos/video7010.mp4
    """
    raw = _load_json_or_jsonl(qa_file)
    out = []
    for i, ex in enumerate(raw):
        vn = (ex.get("video_name") or ex.get("video_id")
              or ex.get("video") or ex.get("vid"))
        if vn is None:
            raise ValueError(f"Sample {i}: no video identifier. Keys: {list(ex.keys())}")
        out.append({
            "id": str(ex.get("question_id") or ex.get("qid") or i),
            "video_name": str(vn),
            "question": ex.get("question") or ex.get("q", ""),
            "gt_answer": str(ex.get("answer") or ex.get("a", "")),
        })
    return out


def load_activitynet_qa(qa_file: str) -> List[Dict]:
    """
    ActivityNet-QA loader. Two-file format (Video-ChatGPT style):
        test_q.json: [{"question_id", "question", "video_name"}, ...]
        test_a.json: [{"question_id", "answer", "type"}, ...]

    Pass either file via --qa_file; the other is auto-discovered by swapping
    'q' <-> 'a' in the filename.  question_id is used to pair them.

    Also supports:
        - single JSON list with both question and answer fields
        - JSONL
    """
    raw = _load_json_or_jsonl(qa_file)

    # Heuristic: if entries only have question (no answer), look for the paired
    # answer file alongside.
    first = raw[0] if raw else {}
    has_question = "question" in first or "q" in first
    has_answer = "answer" in first or "a" in first

    paired_answers = {}
    if has_question and not has_answer:
        # Try to find the sibling answer file
        p = Path(qa_file)
        candidates = []
        for a_name in ("test_a.json", "val_a.json", "train_a.json"):
            if a_name.replace("_a.", "_q.") in p.name:
                candidates.append(p.with_name(p.name.replace("_q.", "_a.")))
        # Generic fallback: replace 'q' with 'a' in stem
        if "_q" in p.stem:
            candidates.append(p.with_name(p.name.replace("_q", "_a")))
        for cand in candidates:
            if cand.exists():
                logging.info(f"Auto-loading paired answers from {cand}")
                a_raw = _load_json_or_jsonl(str(cand))
                for a_ex in a_raw:
                    qid = a_ex.get("question_id") or a_ex.get("qid")
                    if qid is not None:
                        paired_answers[str(qid)] = {
                            "answer": str(a_ex.get("answer") or a_ex.get("a", "")),
                            "type": a_ex.get("type", a_ex.get("answer_type")),
                        }
                break
        if not paired_answers:
            logging.warning(
                f"Questions-only file but no paired answer file found. "
                f"gt_answer will be empty (predictions still produced, "
                f"but you can't score offline)."
            )

    out = []
    for i, ex in enumerate(raw):
        vn = (ex.get("video_name") or ex.get("video_id")
              or ex.get("video") or ex.get("vid"))
        if vn is None:
            raise ValueError(f"Sample {i}: no video identifier. Keys: {list(ex.keys())}")
        qid = str(ex.get("question_id") or ex.get("qid") or i)
        paired = paired_answers.get(qid, {})
        ans = ex.get("answer") or ex.get("a") or paired.get("answer", "")
        answer_type = ex.get(
            "type", ex.get("answer_type", paired.get("type")),
        )
        out.append({
            "id": qid,
            "video_name": str(vn),
            "question": ex.get("question") or ex.get("q", ""),
            "gt_answer": str(ans),
            "answer_type": answer_type,
        })
    return out


LOADERS = {
    "msvd": load_msvd_qa,
    "msrvtt": load_msrvtt_qa,
    "activitynet": load_activitynet_qa,
}


_YESNO_LEADERS = {
    "is", "are", "does", "do", "did", "was", "were", "has", "have",
    "can", "could", "will", "would", "should", "am", "isn't", "aren't",
}

_SHORT_SUFFIX = " Answer the question using a single word or a short phrase."
_YESNO_SUFFIX = " Answer the question with 'yes' or 'no'."


def apply_answer_style(question: str, style: str) -> str:
    """Append an answer-format instruction. Input-only heuristic for 'smart'."""
    q = (question or "").strip()
    if style == "none":
        return q
    if style == "short":
        return q + _SHORT_SUFFIX
    # smart: detect yes/no-style questions by leading auxiliary verb
    first = q.lower().split()[0] if q.split() else ""
    if first in _YESNO_LEADERS:
        return q + _YESNO_SUFFIX
    return q + _SHORT_SUFFIX


def _preprocess_video_frames(frames_np, device: torch.device) -> torch.Tensor:
    """uint8/float (T,H,W,C) → (1, T, C, H, W) SigLIP-normalized on device."""
    frames = torch.from_numpy(frames_np).float()
    if frames.max() > 1.5:
        frames = frames / 255.0
    frames = frames.permute(0, 3, 1, 2).contiguous()
    frames = (frames - 0.5) / 0.5
    return frames.unsqueeze(0).to(device)


def _shard_sibling_glob(output_file: Path) -> Optional[Path]:
    """``activitynet_shard0.jsonl`` → ``activitynet_shard*.jsonl`` in the same dir."""
    m = re.match(r"^(.*_shard)\d+(\.[^.]+)$", output_file.name)
    if m:
        return output_file.parent / f"{m.group(1)}*{m.group(2)}"
    return None


def _collect_skip_jsonl_paths(output_file: Path, skip_glob: Optional[str]) -> List[Path]:
    """JSONL files to scan for finished question_ids (union across all shards)."""
    if skip_glob:
        parent = Path(skip_glob).parent
        pattern = Path(skip_glob).name
        return sorted(parent.glob(pattern))
    sibling = _shard_sibling_glob(output_file)
    if sibling is not None:
        return sorted(output_file.parent.glob(sibling.name))
    return [output_file] if output_file.exists() else []


def _load_done_question_ids(jsonl_paths: List[Path]) -> set:
    """question_ids that already have a pred_answer in any of the given JSONL files."""
    done: set = set()
    for path in jsonl_paths:
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                qid = row.get("question_id")
                if qid is not None and row.get("pred_answer") is not None:
                    done.add(str(qid))
    return done


def resolve_video_path(
    video_dir: Path, video_name: str, extensions: List[str]
) -> Optional[Path]:
    """Search video_dir for a file matching video_name + any extension."""
    for ext in extensions:
        # Some benchmarks use a prefix like 'v_' for ActivityNet
        for candidate in (video_name, f"v_{video_name}"):
            p = video_dir / f"{candidate}{ext}"
            if p.exists():
                return p
    return None


# -------------------------------------------------------------------- #
#  Checkpoint loading
# -------------------------------------------------------------------- #

_STAGE2_RENAME = {
    "model.": "vqa_model.visual_encoder.",
    "trajectory_encoder.": "vqa_model.trajectory_encoder.",
    "presence_estimator.": "vqa_model.presence_estimator.",
    "attn_stats.": "vqa_model.attn_stats.",
    "obs_extractor.": "vqa_model.obs_extractor.",
    "memory.": "vqa_model.memory.",
}


def _rename_stage2_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Map Stage-2 Lightning keys to Stage3VQAModule ``vqa_model.*`` prefixes."""
    renamed = {}
    for k, v in state_dict.items():
        new_k = k
        for old_p, new_p in _STAGE2_RENAME.items():
            if k.startswith(old_p):
                new_k = new_p + k[len(old_p):]
                break
        renamed[new_k] = v
    return renamed


def _load_stage2_weights(module: Stage3VQAModule, checkpoint_path: str) -> None:
    """Load frozen visual pipeline from a Stage-2 checkpoint."""
    logging.info(f"Loading Stage-2 checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    renamed = _rename_stage2_state_dict(state_dict)

    missing, unexpected = module.load_state_dict(renamed, strict=False)
    stage2_missing = [
        m for m in missing
        if m.startswith("vqa_model.") and not m.startswith("vqa_model.projector.")
    ]
    logging.info(f"  Missing (stage2-relevant): {len(stage2_missing)}")
    if 0 < len(stage2_missing) <= 20:
        for m in stage2_missing:
            logging.info(f"    {m}")
    logging.info(f"  Unexpected: {len(unexpected)}")
    critical_prefixes = (
        "vqa_model.visual_encoder.",
        "vqa_model.trajectory_encoder.",
        "vqa_model.presence_estimator.",
    )
    failures = []
    for prefix in critical_prefixes:
        expected = any(
            name.startswith(prefix) for name, _ in module.named_parameters()
        )
        loaded = any(key.startswith(prefix) for key in renamed)
        if expected and not loaded:
            failures.append(prefix)
    if failures:
        raise RuntimeError(
            "Stage-2 checkpoint did not load critical modules: "
            + ", ".join(failures)
        )


def _load_stage3_weights(
    module: Stage3VQAModule,
    checkpoint_path: str,
    allow_missing_visual: bool = False,
) -> None:
    """Load full Stage-3 module (encoder + projector + LoRA)."""
    logging.info(f"Loading Stage-3 checkpoint: {checkpoint_path}")
    s3_ckpt = torch.load(checkpoint_path, map_location="cpu")
    s3_sd = s3_ckpt.get("state_dict", s3_ckpt)
    saved_stage2_cfg = s3_ckpt.get("hyper_parameters", {}).get(
        "_stage2_config",
    )
    if (
        saved_stage2_cfg is not None
        and saved_stage2_cfg != module.stage2_config
    ):
        raise RuntimeError(
            "The Stage-3 checkpoint was trained with a different Stage-2 "
            "runtime config. Pass the matching yaml via --stage2_config."
        )
    missing, unexpected = module.load_state_dict(s3_sd, strict=False)
    logging.info(f"  Stage-3 missing: {len(missing)}, unexpected: {len(unexpected)}")

    n_vis = sum(1 for k in s3_sd if k.startswith("vqa_model.visual_encoder."))
    n_proj = sum(1 for k in s3_sd if "projector." in k)
    n_lora = sum(1 for k in s3_sd if "lora_" in k.lower())
    logging.info(
        f"  Stage-3 ckpt: {n_vis} visual_encoder keys, "
        f"{n_proj} projector keys, {n_lora} LoRA keys"
    )
    if n_vis == 0 and not allow_missing_visual:
        raise RuntimeError(
            "Stage-3 checkpoint contains no visual_encoder weights and no "
            "--stage2_checkpoint was provided."
        )
    if n_proj == 0:
        raise RuntimeError(
            "Stage-3 checkpoint contains no projector weights; refusing random-projector eval."
        )
    expects_lora = any("lora_" in name.lower() for name, _ in module.named_parameters())
    if expects_lora and n_lora == 0:
        raise RuntimeError(
            "The configured model expects LoRA weights, but the Stage-3 "
            "checkpoint contains none."
        )
    missing_projector = [m for m in missing if "projector." in m]
    if missing_projector:
        raise RuntimeError(
            f"Stage-3 checkpoint is missing {len(missing_projector)} projector keys."
        )


# -------------------------------------------------------------------- #
#  Main
# -------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Stage3 on open-ended VideoQA (Video-LLaVA style)."
    )
    parser.add_argument("--config", required=True,
                        help="stage3_vqa_test.yaml or stage3_vqa.yaml")
    parser.add_argument("--stage2_checkpoint", default=None,
                        help="Stage-2 checkpoint for the frozen visual encoder. "
                             "Optional if --stage3_checkpoint is set (Stage-3 "
                             "Lightning ckpt already embeds the encoder). "
                             "Required for pipeline-only tests without Stage-3.")
    parser.add_argument(
        "--stage2_config",
        default=None,
        help="Exact Stage-2 config used to build the frozen visual pipeline.",
    )
    parser.add_argument("--dataset", required=True,
                        choices=list(LOADERS.keys()))
    parser.add_argument("--qa_file", required=True, help="QA JSON file")
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output_file", required=True,
                        help="JSONL file to write predictions to")
    parser.add_argument("--stage3_checkpoint", default=None,
                        help="Stage-3 training checkpoint (encoder + projector + "
                             "LoRA). Sufficient on its own for full eval.")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Limit samples (for pipeline testing)")
    parser.add_argument("--num_frames", type=int, default=100)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--device", default="cuda:0",
                        help="Torch device for this process (use cuda:0 when "
                             "CUDA_VISIBLE_DEVICES pins a single physical GPU).")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Number of (video, question) pairs per forward pass. "
                             "Increase if VRAM allows (same num_frames/image_size).")
    parser.add_argument("--shard_id", type=int, default=0,
                        help="This worker's shard index (0 .. num_shards-1).")
    parser.add_argument("--num_shards", type=int, default=1,
                        help="Split the dataset across workers (e.g. 2 GPUs → 2).")
    parser.add_argument(
        "--skip_glob", default=None,
        help="Glob of JSONL files to treat as already done (default: for "
             "foo_shardN.jsonl outputs, all foo_shard*.jsonl in the same dir).",
    )
    parser.add_argument(
        "--video_extensions", nargs="+",
        default=[".mp4", ".avi", ".mkv", ".webm", ".mov"],
    )
    parser.add_argument(
        "--answer_style", choices=["none", "short", "smart"], default="none",
        help="Append an answer-format instruction to each question. "
             "'none': raw question (training-consistent). "
             "'short': append a single-word/short-phrase instruction to all. "
             "'smart': yes/no-style questions get a yes/no instruction, "
             "everything else gets the short-phrase instruction. "
             "Input-only heuristic (no peeking at GT type).",
    )
    parser.add_argument(
        "--id_subset_file", default=None,
        help="Optional JSON list of question_ids to restrict eval to "
             "(for fast validation on a fixed subset).",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be >= 1")
    if args.num_shards < 1:
        parser.error("--num_shards must be >= 1")
    if not (0 <= args.shard_id < args.num_shards):
        parser.error(f"--shard_id must be in [0, {args.num_shards})")
    if not args.stage2_checkpoint and not args.stage3_checkpoint:
        parser.error(
            "Provide at least one of --stage2_checkpoint or --stage3_checkpoint."
        )

    device = torch.device(args.device)

    # ---- Load QA samples ----
    logging.info(f"Loading {args.dataset} QA from {args.qa_file}")
    samples = LOADERS[args.dataset](args.qa_file)
    if args.id_subset_file:
        keep = set(str(x) for x in json.load(open(args.id_subset_file)))
        samples = [s for s in samples if str(s.get("id")) in keep]
        logging.info(f"Restricted to {len(samples)} samples via {args.id_subset_file}")
    if args.num_samples is not None:
        samples = samples[:args.num_samples]
    total_loaded = len(samples)

    # ---- Global skip, then shard remaining (even split on restart) ----
    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    skip_paths = _collect_skip_jsonl_paths(out_path, args.skip_glob)
    done_ids = _load_done_question_ids(skip_paths)
    if skip_paths:
        logging.info(
            f"Skip scan: {len(done_ids)} done question_ids from "
            f"{len(skip_paths)} file(s) "
            f"({', '.join(p.name for p in skip_paths[:4])}"
            f"{'...' if len(skip_paths) > 4 else ''})"
        )
    if done_ids:
        samples = [s for s in samples if str(s.get("id")) not in done_ids]
        logging.info(
            f"After global skip: {len(samples)} remaining / {total_loaded} loaded"
        )
    if len(samples) == 0:
        logging.info("All samples already in output; nothing to run.")
        return

    total_remaining = len(samples)
    if args.num_shards > 1:
        samples = samples[args.shard_id :: args.num_shards]
    logging.info(
        f"This worker: {len(samples)} samples "
        f"(shard {args.shard_id}/{args.num_shards}, "
        f"{total_remaining} remaining globally, "
        f"batch_size={args.batch_size}, device={args.device})"
    )

    # ---- Build model ----
    logging.info(f"Loading config: {args.config}")
    cfg = load_config(args.config)
    stage2_source_cfg = load_config(args.stage2_config) if args.stage2_config else cfg
    stage2_cfg = {
        k: stage2_source_cfg.get(k) for k in
        ["model", "observation", "trajectory_encoder", "presence", "memory"]
    }

    logging.info(f"Instantiating Stage3VQAModule")
    module = Stage3VQAModule(cfg, stage2_config=stage2_cfg)

    scene_cfg = stage2_source_cfg.get("data", {}).get("scene_cut", {})
    scene_cut_kwargs = {
        "enabled": scene_cfg.get("enable", True),
        "method": scene_cfg.get("method", "hsv_bhattacharyya"),
        "threshold": scene_cfg.get("threshold", 0.35),
        "h_bins": scene_cfg.get("h_bins", 50),
        "s_bins": scene_cfg.get("s_bins", 60),
    }

    # ---- Load checkpoints ----
    # Stage-3 Lightning ckpt is a full module snapshot (encoder was loaded from
    # Stage-2 at train start). For real eval, --stage3_checkpoint alone is enough.
    if args.stage2_checkpoint:
        _load_stage2_weights(module, args.stage2_checkpoint)
    if args.stage3_checkpoint:
        _load_stage3_weights(
            module,
            args.stage3_checkpoint,
            allow_missing_visual=bool(args.stage2_checkpoint),
        )
    elif args.stage2_checkpoint:
        logging.warning(
            "  No --stage3_checkpoint provided. Projector and LoRA will be RANDOMLY INITIALIZED. "
            "This is only useful for pipeline-shape testing, NOT for measuring accuracy."
        )

    module = module.to(device).eval()
    module.llm.eval()

    # ---- Run inference ----
    video_dir = Path(args.video_dir)
    skipped_missing = 0
    skipped_error = 0

    def _write_predictions(fout, batch_examples: List[Dict], preds: List[str]) -> None:
        for ex, pred in zip(batch_examples, preds):
            fout.write(json.dumps({
                "question_id": ex["id"],
                "video_name": ex["video_name"],
                "question": ex["question"],
                "gt_answer": ex["gt_answer"],
                "pred_answer": pred,
                "answer_type": ex.get("answer_type"),
            }) + "\n")
        fout.flush()

    def _run_batch(fout, batch_items: List[Dict]) -> int:
        """Run one micro-batch; return number of samples that errored."""
        frame_list = []
        cut_list = []
        questions = []
        for item in batch_items:
            frames_np = load_video(
                item["_vpath"],
                num_frames=args.num_frames,
                image_size=args.image_size,
            )
            # Scene-cut mask on raw uint8 frames, same detector/threshold as
            # training, so the frozen pipeline behaves identically at eval.
            cut_np, _ = compute_scene_cut_mask(
                frames_np,
                **scene_cut_kwargs,
            )
            cut_list.append(torch.from_numpy(cut_np).bool())
            frame_list.append(
                _preprocess_video_frames(frames_np, device).squeeze(0)
            )
            questions.append(apply_answer_style(item["question"], args.answer_style))

        frames_b = torch.stack(frame_list, dim=0)
        scene_cut_b = torch.stack(cut_list, dim=0).to(device)
        with torch.inference_mode():
            preds = module.generate_answer(
                frames=frames_b,
                questions=questions,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                scene_cut_mask=scene_cut_b,
            )
        _write_predictions(fout, batch_items, preds)
        return 0

    def _run_with_fallback(fout, batch_items: List[Dict]) -> int:
        """Run a batch, recursively isolating a bad sample instead of dropping all."""
        try:
            return _run_batch(fout, batch_items)
        except Exception as e:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(batch_items) == 1:
                logging.warning(
                    f"Sample {batch_items[0]['id']} failed and was skipped: {e}"
                )
                return 1
            mid = len(batch_items) // 2
            logging.warning(
                f"Batch {[item['id'] for item in batch_items]} failed; "
                f"retrying as smaller batches: {e}"
            )
            return (
                _run_with_fallback(fout, batch_items[:mid])
                + _run_with_fallback(fout, batch_items[mid:])
            )

    pending: List[Dict] = []
    pbar = tqdm(total=len(samples), desc=f"eval-{args.dataset}")
    # Append to this shard's file if it already has content.
    write_mode = "a" if out_path.exists() and out_path.stat().st_size > 0 else "w"

    with open(out_path, write_mode) as fout:
        for ex in samples:
            vpath = resolve_video_path(
                video_dir, ex["video_name"], args.video_extensions
            )
            if vpath is None:
                skipped_missing += 1
                pbar.update(1)
                continue

            pending.append({**ex, "_vpath": str(vpath)})
            if len(pending) < args.batch_size:
                continue

            skipped_error += _run_with_fallback(fout, pending)
            pbar.update(len(pending))
            pending = []

        if pending:
            skipped_error += _run_with_fallback(fout, pending)
            pbar.update(len(pending))

    pbar.close()

    logging.info(
        f"Done. Predictions written to {out_path}. "
        f"Skipped: missing_video={skipped_missing}, errors={skipped_error}"
    )

    logging.info(
        "\nNext step: score predictions with GPT judge. See Video-LLaVA "
        "`eval_gpt_review_*.py` or use an OpenAI-compatible scoring script.\n"
        "Each line in the output JSONL has {question_id, question, "
        "gt_answer, pred_answer} which is the standard input format."
    )


if __name__ == "__main__":
    main()
