"""
SlotNarrative Stage 3: Video QA Fine-tuning.

Trainable: TypedObjectTokenProjector + LLM LoRA adapters
Frozen: SigLIP + Adapter + SA + Decoder + TrajectoryEncoder + Presence + Memory

Data: Video-ChatGPT 100K QA pairs
LLM: Qwen2-7B-Instruct (via LLaVA-OneVision style) with LoRA

Usage:
    python scripts/train_stage3_vqa.py \\
        --config configs/stage3_vqa.yaml \\
        --stage2_checkpoint ./outputs/stage2_real/checkpoints/best.ckpt \\
        --output_dir ./outputs/stage3_vqa \\
        --devices 2 --precision bf16-mixed

    # Pipeline sanity check with Qwen2-0.5B (small LLM, same visual pipeline)
    python scripts/train_stage3_vqa.py \\
        --config configs/stage3_vqa_test.yaml \\
        --stage2_checkpoint ./outputs/stage2_real/checkpoints/best.ckpt \\
        --output_dir ./outputs/stage3_vqa_test \\
        --devices 1 --precision bf16-mixed
"""
import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    Callback,
)
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

from models.narrative.vqa_model import SlotNarrativeVQAModel
from data.video_chatgpt_dataset import load_video as load_video_vcg
from data.video_chatgpt_dataset import compute_scene_cut_mask
from utils.config import Config, load_config


# =============================================================================
# Dataset
# =============================================================================

class VideoChatGPTQADataset(Dataset):
    """
    Video-ChatGPT 100K QA dataset, serialized with Qwen/OneVision-style chat template.

    Expected raw annotation format:
        annotation_file: JSON list of dicts, each with:
            - 'video_id' or 'id': str (e.g., 'v_abc123')
            - 'q' or 'question': str
            - 'a' or 'answer': str
        video_dir: directory containing {video_id}.mp4 files

    Final supervised sequence semantics:
        system: fixed system prompt
        user:   "<video>\\n{question}"
        assistant: "{answer}"

    Labels:
        - system/user tokens: -100
        - <video> placeholder token: -100
        - assistant answer tokens: supervised
        - padding: -100

    Notes:
        - We intentionally align "who asks / who answers / what is supervised"
          with Video-ChatGPT semantics.
        - We intentionally align sequence serialization with Qwen2 / OneVision
          style through tokenizer.apply_chat_template(...).
    """

    def __init__(
        self,
        annotation_file: str,
        video_dir: str,
        tokenizer: Any,
        video_token_id: int,
        num_frames: int = 100,
        image_size: int = 384,
        max_length: int = 512,
        system_prompt: str = "You are a helpful assistant.",
        max_retries: int = 3,
        scene_cut_enabled: bool = True,
        scene_cut_method: str = "hsv_bhattacharyya",
        scene_cut_threshold: float = 0.35,
        scene_cut_h_bins: int = 50,
        scene_cut_s_bins: int = 60,
    ):
        super().__init__()
        self.video_dir = video_dir
        self.tokenizer = tokenizer
        self.video_token_id = video_token_id
        self.num_frames = num_frames
        self.image_size = image_size
        self.max_length = max_length
        self.system_prompt = system_prompt
        self.max_retries = max_retries
        # Scene-cut detection — MUST match the Stage-1/Stage-2 regime so the
        # frozen encoder + memory bank see the same cut-aware recurrent reset
        # and appearance-dominant re-ID they were trained/run with.
        self.scene_cut_enabled = scene_cut_enabled
        self.scene_cut_method = scene_cut_method
        self.scene_cut_threshold = scene_cut_threshold
        self.scene_cut_h_bins = scene_cut_h_bins
        self.scene_cut_s_bins = scene_cut_s_bins

        # Load annotations
        with open(annotation_file, "r") as f:
            self.annotations = json.load(f)

        # Filter annotations with existing video file
        valid = []
        for ann in self.annotations:
            vid = ann.get("video_id", ann.get("id", ""))
            if not vid:
                continue

            for ext in [".mp4", ".avi", ".mkv", ".webm"]:
                p1 = os.path.join(video_dir, f"{vid}{ext}")
                p2 = os.path.join(video_dir, f"v_{vid}{ext}")

                if os.path.exists(p1):
                    ann["_video_path"] = p1
                    valid.append(ann)
                    break
                elif os.path.exists(p2):
                    ann["_video_path"] = p2
                    valid.append(ann)
                    break

        self.annotations = valid
        logging.info(f"Loaded {len(self.annotations)} valid QA pairs from {annotation_file}")

        # SigLIP normalization
        self.normalize_mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
        self.normalize_std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)

        # Sanity checks for tokenizer
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            raise ValueError("tokenizer.pad_token_id is required for batched padding.")

        if not hasattr(self.tokenizer, "apply_chat_template"):
            raise ValueError(
                "Current tokenizer does not support apply_chat_template(). "
                "For Qwen2 / OneVision-style serialization, please use an instruct/chat tokenizer."
            )

        # Some Qwen-compatible tokenizers may not ship a chat_template string.
        # In that case, install a simple Qwen-style fallback template.
        if not getattr(self.tokenizer, "chat_template", None):
            self.tokenizer.chat_template = (
                "{% for message in messages %}"
                "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n'}}"
                "{% endfor %}"
                "{% if add_generation_prompt %}{{'<|im_start|>assistant\\n'}}{% endif %}"
            )
            logging.warning(
                "tokenizer.chat_template was missing; installed a simple Qwen-style fallback template."
            )

    def _load_video(self, video_path: str):
        """
        Load and preprocess video frames. Returns (frames (T,C,H,W),
        scene_cut_mask (T-1,) bool tensor).
        Reuses the Stage2 / Video-ChatGPT loading path.
        """
        frames = load_video_vcg(
            video_path=video_path,
            num_frames=self.num_frames,
            image_size=self.image_size,
        )  # (T, H, W, 3), uint8

        # Compute scene-cut mask on the RAW uint8 RGB frames, BEFORE
        # normalization (the HSV detector expects uint8 RGB). Same detector and
        # threshold as Stage 1/2.
        cut_np, _ = compute_scene_cut_mask(
            frames,
            enabled=self.scene_cut_enabled,
            method=self.scene_cut_method,
            threshold=self.scene_cut_threshold,
            h_bins=self.scene_cut_h_bins,
            s_bins=self.scene_cut_s_bins,
        )
        scene_cut_mask = torch.from_numpy(cut_np).bool()  # (T-1,)

        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        frames = (frames - self.normalize_mean) / self.normalize_std
        return frames, scene_cut_mask

    def _build_messages(self, question: str, answer: str) -> List[Dict[str, str]]:
        question = question.strip()
        answer = answer.strip()
        user_content = f"<video>\n{question}"

        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer},
        ]

    def _tokenize_conversation(
        self,
        question: str,
        answer: str,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """
        Build Qwen/OneVision-style chat sequence and assistant-only labels.

        Strategy:
            prompt_messages = [system, user]
            full_messages   = [system, user, assistant]

            prompt_ids = apply_chat_template(..., add_generation_prompt=True)
            full_ids   = apply_chat_template(..., add_generation_prompt=False)

        We then require prompt_ids to be an exact prefix of full_ids.
        Labels supervise only assistant continuation (full_ids[prompt_len:]).

        This preserves Video-ChatGPT semantics while respecting Qwen-style serialization.
        """
        if not question.strip() or not answer.strip():
            return None

        prompt_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"<video>\n{question.strip()}"},
        ]
        full_messages = prompt_messages + [{"role": "assistant", "content": answer.strip()}]

        prompt_ids = self.tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        full_ids = self.tokenizer.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
        )

        if not isinstance(prompt_ids, list):
            prompt_ids = list(prompt_ids)
        if not isinstance(full_ids, list):
            full_ids = list(full_ids)

        # Truncate only after full sequence serialization.
        if len(full_ids) > self.max_length:
            full_ids = full_ids[: self.max_length]

        prompt_len = min(len(prompt_ids), len(full_ids))

        # Strong consistency check: prompt sequence must be an exact prefix.
        if full_ids[:prompt_len] != prompt_ids[:prompt_len]:
            return None

        input_ids = torch.tensor(full_ids, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)

        labels = input_ids.clone()
        labels[:prompt_len] = -100

        # Require exactly one <video> placeholder token before model-side replacement.
        num_video_tokens = (input_ids == self.video_token_id).sum().item()
        if num_video_tokens != 1:
            return None

        # If truncation removed all supervised assistant tokens, drop this sample.
        if torch.all(labels.eq(-100)):
            return None

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        import random

        for attempt in range(self.max_retries + 1):
            try_idx = idx if attempt == 0 else random.randint(0, len(self) - 1)
            ann = self.annotations[try_idx]

            try:
                video, scene_cut_mask = self._load_video(ann["_video_path"])  # (T,C,H,W), (T-1,)

                question = ann.get("q", ann.get("question", ""))
                answer = ann.get("a", ann.get("answer", ""))

                text_pack = self._tokenize_conversation(question=question, answer=answer)
                if text_pack is None:
                    raise ValueError("conversation tokenization failed or produced invalid supervision.")

                return {
                    "video": video,
                    "scene_cut_mask": scene_cut_mask,
                    "input_ids": text_pack["input_ids"],
                    "attention_mask": text_pack["attention_mask"],
                    "labels": text_pack["labels"],
                }

            except Exception as e:
                if attempt == self.max_retries:
                    logging.warning(f"Failed to load sample {try_idx}: {e}")
                    return None


class Stage3Collator:
    """Pad batched text with tokenizer.pad_token_id; stack videos."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = int(pad_token_id)

    def __call__(self, batch: List[Optional[Dict[str, torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        batch = [b for b in batch if b is not None]
        if len(batch) == 0:
            raise ValueError("All samples in the current batch are invalid.")

        videos = torch.stack([b["video"] for b in batch])

        # Scene-cut masks: num_frames is fixed for Stage 3, so each (T-1,) mask
        # is the same length and can be stacked directly. Guard the (unlikely)
        # case where a sample lacks the key.
        if all("scene_cut_mask" in b for b in batch):
            scene_cut_mask = torch.stack([b["scene_cut_mask"].bool() for b in batch])
        else:
            scene_cut_mask = None

        max_len = max(b["input_ids"].shape[0] for b in batch)

        input_ids = torch.full(
            (len(batch), max_len),
            fill_value=self.pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros(len(batch), max_len, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)

        for i, b in enumerate(batch):
            L = b["input_ids"].shape[0]
            input_ids[i, :L] = b["input_ids"]
            attention_mask[i, :L] = b["attention_mask"]
            labels[i, :L] = b["labels"]

        return {
            "video": videos,
            "scene_cut_mask": scene_cut_mask,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# =============================================================================
# LightningModule
# =============================================================================

class Stage3VQAModule(pl.LightningModule):
    """
    Stage 3 VQA fine-tuning module.

    Trainable:
        - projector
        - LLM LoRA adapters

    Frozen:
        - visual encoder pipeline inherited from Stage 2
    """

    def __init__(self, cfg: Config, stage2_config: Dict):
        super().__init__()
        self.stage2_config = {
            key: stage2_config.get(key, {})
            for key in (
                "model", "observation", "trajectory_encoder",
                "presence", "memory",
            )
        }
        self.save_hyperparameters({
            **cfg.to_dict(),
            "_stage2_config": self.stage2_config,
        })
        self.cfg = cfg

        # ---- Build visual encoder + projector ----
        projector_cfg = cfg.get("projector", {})
        self.vqa_model = SlotNarrativeVQAModel(
            stage2_config=self.stage2_config,
            projector_config=projector_cfg,
        )

        # Explicitly freeze all visual-side parameters first.
        for p in self.vqa_model.parameters():
            p.requires_grad = False

        # Re-enable only projector parameters.
        for p in self.vqa_model.projector.parameters():
            p.requires_grad = True

        # Patch bypass projector (if enabled) is also trainable.
        if getattr(self.vqa_model, "patch_projector", None) is not None:
            for p in self.vqa_model.patch_projector.parameters():
                p.requires_grad = True

        # ---- Build LLM with LoRA ----
        llm_cfg = cfg.get("llm", {})
        llm_name = llm_cfg.get("model_name", "Qwen/Qwen2-7B-Instruct")

        logging.info(f"Loading LLM: {llm_name}")
        # NOTE: Qwen2 uses tiktoken-based tokenizer; the fast version is the
        # default and is well-tested. LLaVA-1.5's `use_fast=False` was a
        # workaround for SentencePiece + Vicuna and does not apply to Qwen2.
        # Using fast tokenizer ensures consistent behaviour with LLaVA-OneVision
        # official code and avoids potential chat-template inconsistencies.
        self.tokenizer = AutoTokenizer.from_pretrained(
            llm_name,
            trust_remote_code=True,
        )
        self.tokenizer.padding_side = "right"

        if self.tokenizer.pad_token is None:
            # Common practice for causal LM fine-tuning
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Add special token for video placeholder
        special_tokens = {"additional_special_tokens": ["<video>"]}
        num_new_tokens = self.tokenizer.add_special_tokens(special_tokens)
        self.video_token_id = self.tokenizer.convert_tokens_to_ids("<video>")

        # Sanity check: <video> must tokenize to exactly one token id
        # (apply_chat_template treats content as plain text then tokenizes; if
        # the special-token registration failed, <video> would be split into
        # several BPE pieces and the forward pass would crash on every sample).
        _probe = self.tokenizer("<video>", add_special_tokens=False)["input_ids"]
        assert len(_probe) == 1 and _probe[0] == self.video_token_id, (
            f"<video> token registration failed: tokenized to {_probe} "
            f"(expected single id [{self.video_token_id}]). Check tokenizer "
            f"version / fast-vs-slow setting."
        )

        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        if num_new_tokens > 0:
            self.llm.resize_token_embeddings(len(self.tokenizer))

        # Apply LoRA to LLM (optional; disable via llm.lora.enable: false)
        lora_cfg = llm_cfg.get("lora", {})
        lora_enabled = lora_cfg.get("enable", lora_cfg.get("r", 16) > 0)
        if lora_enabled:
            lora_config = LoraConfig(
                r=lora_cfg.get("r", 16),
                lora_alpha=lora_cfg.get("alpha", 32),
                lora_dropout=lora_cfg.get("dropout", 0.05),
                target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.llm = get_peft_model(self.llm, lora_config)

            if hasattr(self.llm, "print_trainable_parameters"):
                self.llm.print_trainable_parameters()
        else:
            for p in self.llm.parameters():
                p.requires_grad = False
            logging.info("LoRA disabled — LLM frozen")

        # ---- Config ----
        self.optimizer_cfg = cfg.get("optimizer", {})
        self.scheduler_cfg = cfg.get("scheduler", {})
        data_cfg = cfg.get("data", {})
        self.system_prompt = data_cfg.get(
            "system_prompt", "You are a helpful assistant."
        )
        self.num_slots = self.vqa_model.visual_encoder.num_slots

    def forward(self, batch):
        frames = batch["video"]  # expected (B, T, C, H, W)

        # Keep compatibility with accidental (B, C, T, H, W)
        if frames.dim() == 5 and frames.shape[1] == 3 and frames.shape[2] > 3:
            frames = frames.permute(0, 2, 1, 3, 4)

        # Let autocast decide precision later; keep tensor format clean here.
        frames = frames.contiguous()

        scene_cut_mask = batch.get("scene_cut_mask", None)

        # Frozen visual encoder + trainable projector
        proj_out = self.vqa_model.get_object_tokens(frames, scene_cut_mask=scene_cut_mask)
        object_tokens = proj_out["object_tokens"]  # (B, M*(1+J), D)
        token_mask = proj_out["token_mask"]        # (B, M*(1+J))

        input_ids = batch["input_ids"]             # (B, L)
        attention_mask = batch["attention_mask"]   # (B, L)
        labels = batch["labels"]                   # (B, L)

        # Text embeddings from (LoRA-wrapped) LLM
        text_embeds = self.llm.get_input_embeddings()(input_ids)  # (B, L, D)

        # Find the single <video> placeholder in each sample
        video_positions = (input_ids == self.video_token_id)

        new_embeds_list = []
        new_attn_list = []
        new_labels_list = []

        B = input_ids.shape[0]
        num_obj_tokens = object_tokens.shape[1]

        for b in range(B):
            vid_pos = torch.where(video_positions[b])[0]

            if len(vid_pos) != 1:
                raise ValueError(
                    f"Each sample must contain exactly one <video> token before replacement, "
                    f"but sample {b} has {len(vid_pos)}."
                )

            pos = vid_pos[0].item()

            before = text_embeds[b, :pos]
            obj = object_tokens[b]
            after = text_embeds[b, pos + 1:]

            new_embeds = torch.cat([before, obj, after], dim=0)

            before_attn = attention_mask[b, :pos]
            obj_attn = token_mask[b].to(dtype=attention_mask.dtype)
            after_attn = attention_mask[b, pos + 1:]
            new_attn = torch.cat([before_attn, obj_attn, after_attn], dim=0)

            before_labels = labels[b, :pos]
            obj_labels = torch.full(
                (num_obj_tokens,),
                -100,
                device=labels.device,
                dtype=labels.dtype,
            )
            after_labels = labels[b, pos + 1:]
            new_label = torch.cat([before_labels, obj_labels, after_labels], dim=0)

            new_embeds_list.append(new_embeds)
            new_attn_list.append(new_attn)
            new_labels_list.append(new_label)

        # Pad variable-length object-token-expanded sequences
        max_len = max(e.shape[0] for e in new_embeds_list)
        llm_dim = text_embeds.shape[-1]

        padded_embeds = torch.zeros(
            B, max_len, llm_dim,
            device=text_embeds.device,
            dtype=text_embeds.dtype,
        )
        padded_attn = torch.zeros(
            B, max_len,
            device=attention_mask.device,
            dtype=attention_mask.dtype,
        )
        padded_labels = torch.full(
            (B, max_len),
            -100,
            device=labels.device,
            dtype=labels.dtype,
        )

        for b in range(B):
            L = new_embeds_list[b].shape[0]
            padded_embeds[b, :L] = new_embeds_list[b]
            padded_attn[b, :L] = new_attn_list[b]
            padded_labels[b, :L] = new_labels_list[b]

        outputs = self.llm(
            inputs_embeds=padded_embeds,
            attention_mask=padded_attn,
            labels=padded_labels,
        )
        return outputs

    def training_step(self, batch, batch_idx):
        outputs = self.forward(batch)
        loss = outputs.loss
        self.log("train/loss", loss, prog_bar=True, sync_dist=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        outputs = self.forward(batch)
        loss = outputs.loss
        self.log("val/loss", loss, prog_bar=True, sync_dist=True, on_epoch=True)
        return loss

    # ================================================================
    # Inference / generation API for eval scripts
    # ================================================================

    def _build_inference_prompt_ids(self, question: str) -> List[int]:
        """Build the prompt token ids (system + user + generation prompt).

        Mirrors the training-time chat template used by the dataset, but with
        ``add_generation_prompt=True`` so the assistant slot is open and the
        LLM fills it via ``.generate(...)``.
        """
        question = (question or "").strip()
        if not question:
            raise ValueError("Empty question passed to generate_answer.")

        prompt_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"<video>\n{question}"},
        ]
        prompt_ids = self.tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        return list(prompt_ids)

    @torch.no_grad()
    def generate_answer(
        self,
        frames: torch.Tensor,
        questions: List[str],
        max_new_tokens: int = 64,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        scene_cut_mask: Optional[torch.Tensor] = None,
    ) -> List[str]:
        """Generate text answers for a batch of (video, question) pairs.

        Args:
            frames: (B, T, C, H, W) SigLIP-normalized video tensor on this
                module's device.
            questions: list of B question strings.
            max_new_tokens, do_sample, temperature, top_p: standard HF
                generate args. For deterministic eval keep ``do_sample=False``
                so the only randomness comes from the inputs.

        Returns:
            List of B decoded answer strings (assistant continuation only,
            with leading/trailing whitespace stripped and special tokens
            removed).
        """
        if frames.dim() == 5 and frames.shape[1] == 3 and frames.shape[2] > 3:
            frames = frames.permute(0, 2, 1, 3, 4)
        frames = frames.contiguous()
        B = frames.shape[0]
        if len(questions) != B:
            raise ValueError(
                f"frames batch size ({B}) != questions count ({len(questions)})"
            )

        device = frames.device

        # 1) Visual tokens from the frozen Stage-2 pipeline
        proj_out = self.vqa_model.get_object_tokens(frames, scene_cut_mask=scene_cut_mask)
        object_tokens = proj_out["object_tokens"]   # (B, M*(1+J), D)
        token_mask = proj_out["token_mask"]          # (B, M*(1+J))

        # 2) Tokenize each prompt (without the assistant answer), then locate
        #    the single <video> placeholder and splice in the object tokens
        #    via the same recipe as ``forward``.
        prompt_ids_per_sample = [
            self._build_inference_prompt_ids(q) for q in questions
        ]

        # Right-pad token ids so we can do a single embedding lookup.
        max_prompt_len = max(len(ids) for ids in prompt_ids_per_sample)
        pad_id = int(self.tokenizer.pad_token_id)

        input_ids = torch.full(
            (B, max_prompt_len), fill_value=pad_id,
            dtype=torch.long, device=device,
        )
        attention_mask = torch.zeros(
            (B, max_prompt_len), dtype=torch.long, device=device,
        )
        for b, ids in enumerate(prompt_ids_per_sample):
            L = len(ids)
            input_ids[b, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[b, :L] = 1

        # Confirm each prompt has exactly one <video> marker
        for b in range(B):
            n_vid = int((input_ids[b] == self.video_token_id).sum().item())
            if n_vid != 1:
                raise ValueError(
                    f"Sample {b}: expected exactly one <video> token in "
                    f"prompt, got {n_vid}. Check chat template."
                )

        # Get text embeddings
        text_embeds = self.llm.get_input_embeddings()(input_ids)  # (B, L_p, D)
        llm_dim = text_embeds.shape[-1]

        # Splice: replace each <video> with the M*(1+J) object tokens
        new_embeds_list: List[torch.Tensor] = []
        new_attn_list: List[torch.Tensor] = []

        for b in range(B):
            vid_pos_t = torch.where(input_ids[b] == self.video_token_id)[0]
            pos = int(vid_pos_t[0].item())
            valid_prompt_len = int(attention_mask[b].sum().item())

            before = text_embeds[b, :pos]
            obj = object_tokens[b].to(dtype=text_embeds.dtype)
            after = text_embeds[b, pos + 1 : valid_prompt_len]
            new_emb = torch.cat([before, obj, after], dim=0)

            before_a = attention_mask[b, :pos]
            obj_a = token_mask[b].to(dtype=attention_mask.dtype)
            after_a = attention_mask[b, pos + 1 : valid_prompt_len]
            new_a = torch.cat([before_a, obj_a, after_a], dim=0)

            new_embeds_list.append(new_emb)
            new_attn_list.append(new_a)

        # Left-pad so generation continues from the actual end of each prompt.
        # (HF's generate with inputs_embeds + right-pad would write tokens past
        # the pad region for the shorter sequences.)
        max_len = max(e.shape[0] for e in new_embeds_list)
        padded_embeds = torch.zeros(
            (B, max_len, llm_dim),
            dtype=text_embeds.dtype, device=device,
        )
        padded_attn = torch.zeros(
            (B, max_len), dtype=attention_mask.dtype, device=device,
        )
        for b in range(B):
            L = new_embeds_list[b].shape[0]
            # Left-pad: place real tokens at the right end.
            padded_embeds[b, -L:] = new_embeds_list[b]
            padded_attn[b, -L:] = new_attn_list[b]

        # 3) Generate
        gen_kwargs = {
            "inputs_embeds": padded_embeds,
            "attention_mask": padded_attn,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": pad_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        # When generating from ``inputs_embeds``:
        #   - transformers >= 4.36 returns ONLY the newly-generated token ids.
        #   - older versions return prompt-text + new tokens, but the prompt
        #     portion here is unmeaningful (inputs_embeds has no token-id view
        #     of the spliced visual tokens), so we conservatively decode only
        #     the trailing ``max_new_tokens`` slice. This is correct for both
        #     versions because:
        #       * new version: gen_ids.shape[1] <= max_new_tokens → slice is
        #         the full output
        #       * old version: gen_ids.shape[1] > max_new_tokens → slice trims
        #         the meaningless prompt-id padding and keeps the real answer
        gen_ids = self.llm.generate(**gen_kwargs)
        if gen_ids.shape[1] > max_new_tokens:
            gen_ids = gen_ids[:, -max_new_tokens:]

        answers = self.tokenizer.batch_decode(
            gen_ids, skip_special_tokens=True,
        )
        return [a.strip() for a in answers]

    def configure_optimizers(self):
        """
        Param groups:
            - projector (mm_projector): typically lr ~ 2e-5 (LLaVA-1.5)
            - LLM LoRA: typically lr ~ 2e-4 (LLaVA-1.5; 10x projector)

        Config keys:
            optimizer.projector_lr   (default = optimizer.lr or 2e-5)
            optimizer.llm_lora_lr    (default = optimizer.lr or 2e-5)
            optimizer.weight_decay   (default 0.0)
            optimizer.betas          (default [0.9, 0.999])

        Important: the scheduler's min_lr_ratio is computed against EACH
        param group's own base lr (LambdaLR multiplies the ratio onto each
        group's lr separately), so passing a single ratio (e.g. 0.001) is
        correct under differential LR.
        """
        # Default lr is just a fallback if neither projector_lr nor
        # llm_lora_lr is set in the YAML.
        default_lr = float(self.optimizer_cfg.get("lr", 2e-5))
        projector_lr = float(self.optimizer_cfg.get("projector_lr", default_lr))
        llm_lora_lr = float(self.optimizer_cfg.get("llm_lora_lr", default_lr))
        weight_decay = float(self.optimizer_cfg.get("weight_decay", 0.0))
        betas = tuple(self.optimizer_cfg.get("betas", [0.9, 0.999]))

        projector_params = []
        llm_lora_params = []

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("vqa_model.projector.") or name.startswith("vqa_model.patch_projector."):
                projector_params.append(p)
            else:
                llm_lora_params.append(p)

        param_groups = []
        if len(projector_params) > 0:
            param_groups.append(
                {
                    "params": projector_params,
                    "lr": projector_lr,
                    "weight_decay": weight_decay,
                    "name": "projector",
                }
            )
        if len(llm_lora_params) > 0:
            param_groups.append(
                {
                    "params": llm_lora_params,
                    "lr": llm_lora_lr,
                    "weight_decay": weight_decay,
                    "name": "llm_lora",
                }
            )

        # Visible at startup so we can confirm differential LR is in effect.
        if self.trainer is None or self.trainer.is_global_zero:
            obj_proj_n = sum(
                p.numel()
                for p in self.vqa_model.projector.parameters()
                if p.requires_grad
            )
            patch_proj_n = 0
            if getattr(self.vqa_model, "patch_projector", None) is not None:
                patch_proj_n = sum(
                    p.numel()
                    for p in self.vqa_model.patch_projector.parameters()
                    if p.requires_grad
                )
            for g in param_groups:
                n = sum(p.numel() for p in g["params"])
                breakdown = ""
                if g.get("name") == "projector" and patch_proj_n > 0:
                    breakdown = f" (object={obj_proj_n:,} patch={patch_proj_n:,})"
                logging.info(
                    f"  optim group [{g.get('name', '?')}]: lr={g['lr']:.2e}  "
                    f"params={n:,}{breakdown}  wd={g['weight_decay']}"
                )

        optimizer = torch.optim.AdamW(
            param_groups,
            betas=betas,
        )

        total_steps = self.trainer.estimated_stepping_batches
        warmup_ratio = self.scheduler_cfg.get("warmup_ratio", None)
        if warmup_ratio is not None:
            warmup_steps = int(total_steps * float(warmup_ratio))
        else:
            warmup_steps = int(self.scheduler_cfg.get("warmup_steps", 100))

        # min_lr_ratio is a *ratio*, not an absolute value — applied multiplicatively
        # to each param group's own base lr by LambdaLR. This is the correct semantics
        # under differential LR. Default 0.001 = final lr is 0.1% of max.
        min_lr_ratio = float(self.scheduler_cfg.get("min_lr_ratio", 0.001))

        def lr_lambda(step: int):
            if step < warmup_steps:
                return float(step) / max(warmup_steps, 1)

            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            progress = min(max(progress, 0.0), 1.0)

            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return max(min_lr_ratio, cosine)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        if self.trainer is None or self.trainer.is_global_zero:
            logging.info(
                f"  scheduler: cosine, total_steps={total_steps}, "
                f"warmup_steps={warmup_steps}, min_lr_ratio={min_lr_ratio}"
            )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


# =============================================================================
# Callbacks
# =============================================================================


def _flush_logging_handlers() -> None:
    for h in logging.getLogger().handlers:
        try:
            h.flush()
        except Exception:
            pass


class TrainFileLogEveryNStepsCallback(Callback):
    """Write training metrics to ``train.log`` (via :mod:`logging`) on rank 0.

    ``Trainer(log_every_n_steps=...)`` controls TensorBoard/CSV flush cadence in **optimizer
    steps**; it does **not** emit Python ``logging`` lines.

    With ``accumulate_grad_batches>1``, ``trainer.global_step`` (optimizer steps) and the
    tqdm micro-batch counter diverge by that factor — waiting for ``global_step % N`` can
    mean **no train.log lines for hundreds of micro-batches**. We therefore key this
    callback off **``batch_idx``** (same cadence as tqdm on rank 0) while still printing
    ``optimizer_step`` in each line for comparison with LR schedule / checkpoints.
    """

    def __init__(self, log_every_n_steps: int = 50):
        super().__init__()
        self.log_every = max(1, int(log_every_n_steps))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero or trainer.sanity_checking:
            return
        b = int(batch_idx) + 1
        if b % self.log_every != 0:
            return

        m = trainer.callback_metrics
        opt_step = int(trainer.global_step)
        try:
            total_opt = int(trainer.estimated_stepping_batches)
        except Exception:
            total_opt = trainer.max_steps or 0

        nb = trainer.num_training_batches
        if nb is None or (isinstance(nb, float) and math.isinf(nb)):
            batch_frac = f"micro_batch={b}/?"
        else:
            batch_frac = f"micro_batch={b}/{int(nb)}"

        parts = [
            f"Epoch {trainer.current_epoch:3d}/{trainer.max_epochs}",
            batch_frac,
            f"optimizer_step={opt_step}/{total_opt}",
        ]
        loss = m.get("train/loss_step", m.get("train/loss"))
        if loss is not None:
            v = loss.item() if isinstance(loss, torch.Tensor) else float(loss)
            parts.append(f"loss: {v:.4f}")

        for k in sorted(m.keys()):
            if not isinstance(k, str) or not k.startswith("lr"):
                continue
            val = m[k]
            if val is None:
                continue
            nv = val.item() if isinstance(val, torch.Tensor) else float(val)
            short = k.split("/")[-1]
            parts.append(f"{short}={nv:.2e}")

        logging.info(" | ".join(parts))
        _flush_logging_handlers()


class MicroBatchPeriodicCheckpointCallback(Callback):
    """Full Lightning checkpoints every ``save_every_steps`` **micro-batches** on rank 0.

    ``ModelCheckpoint(every_n_train_steps=N)`` counts **optimizer / ``global_step``** ticks, which
    with ``accumulate_grad_batches>1`` fires ~N× slower than tqdm's batch counter. This callback
    matches the yaml name ``save_every_steps`` to **rank-0 dataloader batches** (same cadence as
    ``TrainFileLogEveryNStepsCallback`` / tqdm).

    ``Trainer.save_checkpoint`` must run on **all** ranks under DDP; rank 0 decides *whether* to
    save and broadcasts the flag + filename index.
    """

    def __init__(self, every_n_micro_batches: int, dirpath: Path, filename_prefix: str = "step"):
        super().__init__()
        self.every = max(1, int(every_n_micro_batches))
        self.dirpath = Path(dirpath)
        self.prefix = filename_prefix
        self._rank0_micro: int = 0

    @property
    def state_key(self) -> str:
        return f"MicroBatchPeriodicCheckpointCallback(every={self.every})"

    def state_dict(self) -> dict:
        return {"rank0_micro": self._rank0_micro}

    def load_state_dict(self, state_dict: dict) -> None:
        self._rank0_micro = int(state_dict.get("rank0_micro", 0))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.sanity_checking or bool(getattr(trainer, "fast_dev_run", False)):
            return

        should_save = False
        micro_for_name = 0
        if trainer.is_global_zero:
            self._rank0_micro += 1
            if self._rank0_micro % self.every == 0:
                should_save = True
                micro_for_name = self._rank0_micro

        should_save = bool(trainer.strategy.broadcast(should_save, src=0))
        micro_for_name = int(trainer.strategy.broadcast(micro_for_name, src=0))
        if not should_save:
            return

        self.dirpath.mkdir(parents=True, exist_ok=True)
        fp = (self.dirpath / f"{self.prefix}{micro_for_name:06d}.ckpt").resolve()
        trainer.save_checkpoint(str(fp))


class EpochProgressCallback(Callback):
    """
    Per-epoch tqdm progress bar on rank 0.

    Lazy-created on the first ``on_train_batch_start`` of each epoch so that
    resuming from a mid-epoch checkpoint (where Lightning does NOT re-fire
    ``on_train_epoch_start``) still gets a progress bar, correctly started
    at the resumed batch index.
    """

    def __init__(self):
        self.pbar = None
        self._current_epoch = None

    def _maybe_init(self, trainer, batch_idx: int) -> None:
        if not trainer.is_global_zero:
            return

        if self.pbar is not None and self._current_epoch == trainer.current_epoch:
            return

        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None

        total = trainer.num_training_batches
        if total is None or (isinstance(total, float) and math.isinf(total)):
            total = None  # let tqdm show an indeterminate bar

        self.pbar = tqdm(
            total=total,
            initial=batch_idx,
            desc=f"Epoch {trainer.current_epoch}",
            unit="batch",
            dynamic_ncols=True,
        )
        self._current_epoch = trainer.current_epoch

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._maybe_init(trainer, batch_idx)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.pbar and trainer.is_global_zero:
            self.pbar.update(1)
            loss = trainer.callback_metrics.get("train/loss_step") or trainer.callback_metrics.get("train/loss")
            if loss is not None:
                self.pbar.set_postfix(loss=f"{loss:.4f}")

    def on_train_epoch_end(self, trainer, pl_module):
        if self.pbar:
            self.pbar.close()
            self.pbar = None
        self._current_epoch = None

        if trainer.is_global_zero:
            metrics = trainer.callback_metrics
            loss = metrics.get("train/loss_epoch", metrics.get("train/loss"))
            if loss is not None:
                logging.info(f"Epoch {trainer.current_epoch} | train/loss: {loss:.4f}")
                _flush_logging_handlers()


class StepCheckpointCleanupCallback(Callback):
    """
    Deletes intra-epoch step-level checkpoints once the training epoch ends.

    Rationale:
        Large-model training (e.g. 8B LLM here) produces very big ckpts
        (~15-30GB). We still want a periodic safety snapshot every N steps
        so we can resume after a crash inside an epoch, but once the epoch
        has finished and its end-of-epoch ckpt is on disk, those intra-epoch
        snapshots are redundant and should be reclaimed.

    Mechanics:
        - Lightning calls ``on_train_epoch_end`` twice: first non-monitoring
          callbacks (this cleanup runs here), then ``ModelCheckpoint`` saves
          ``epoch*.ckpt`` + ``last.ckpt``. So step snapshots are removed *before*
          the epoch checkpoint is written — epoch files are never matched by
          ``step*.ckpt`` and live only under ``checkpoints/`` (not ``step_snapshots/``).
        - Only rank 0 performs deletion, then barriers to keep ranks in sync.
    """

    def __init__(self, checkpoint_dir: Path, step_prefix: str = "step"):
        super().__init__()
        self.checkpoint_dir = Path(checkpoint_dir)
        self.step_prefix = step_prefix

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.is_global_zero:
            if self.checkpoint_dir.exists():
                removed = 0
                for p in self.checkpoint_dir.glob(f"{self.step_prefix}*.ckpt"):
                    try:
                        p.unlink()
                        removed += 1
                    except OSError as e:
                        logging.warning(f"[ckpt-cleanup] failed to delete {p}: {e}")
                if removed:
                    logging.info(
                        f"[ckpt-cleanup] epoch {trainer.current_epoch} done, "
                        f"removed {removed} intra-epoch step ckpt(s) from {self.checkpoint_dir}"
                    )

        if trainer.world_size > 1 and torch.distributed.is_initialized():
            torch.distributed.barrier()


# =============================================================================
# Main
# =============================================================================

def setup_logging(output_dir: Path, rank: int = 0):
    if rank != 0:
        return

    output_dir = Path(output_dir).expanduser().resolve()
    log_path = output_dir / "train.log"

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    # Avoid duplicate handlers if main() is re-run in the same interpreter.
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None) == str(log_path):
            return

    fh = logging.FileHandler(log_path, mode="a")
    fh.setFormatter(formatter)

    ch = logging.StreamHandler()
    ch.setFormatter(formatter)

    root.addHandler(fh)
    root.addHandler(ch)


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 3: Video QA Fine-tuning")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--stage2_config",
        type=str,
        default=None,
        help="Stage 2 config (for model architecture). If not set, uses the whole --config dict as stage2_config.",
    )
    parser.add_argument(
        "--stage2_checkpoint",
        type=str,
        required=True,
        help="Stage 2 checkpoint to load frozen visual encoder from",
    )
    parser.add_argument("--output_dir", type=str, default="./outputs/stage3_vqa")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--precision", type=str, default="bf16-mixed")
    parser.add_argument("--strategy", type=str, default="auto")
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rank = int(os.environ.get("LOCAL_RANK", 0))
    setup_logging(output_dir, rank)

    # Load configs
    cfg = load_config(args.config)
    if args.stage2_config:
        stage2_cfg = load_config(args.stage2_config)
        stage2_config = stage2_cfg.to_dict()
    else:
        logging.warning(
            "--stage2_config was not provided; Stage-3 will rebuild the frozen "
            "Stage-2 runtime from the Stage-3 yaml. Pass the exact Stage-2 yaml "
            "to avoid memory/re-ID configuration drift."
        )
        stage2_config = cfg.to_dict()

    # Build module
    module = Stage3VQAModule(cfg, stage2_config)

    # Load Stage 2 visual encoder weights
    if not os.path.exists(args.stage2_checkpoint):
        raise FileNotFoundError(
            f"Stage-2 checkpoint not found: {args.stage2_checkpoint}"
        )
    if os.path.exists(args.stage2_checkpoint):
        if rank == 0:
            logging.info(f"Loading Stage 2 weights from: {args.stage2_checkpoint}")

        ckpt = torch.load(args.stage2_checkpoint, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)

        # Map keys: Stage 2 saves as 'model.*', Stage 3 expects 'vqa_model.visual_encoder.*'
        mapped = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_k = k.replace("model.", "vqa_model.visual_encoder.", 1)
                mapped[new_k] = v
            elif k.startswith("trajectory_encoder."):
                mapped[f"vqa_model.{k}"] = v
            elif k.startswith("presence_estimator."):
                mapped[f"vqa_model.{k}"] = v
            elif k.startswith("attn_stats."):
                mapped[f"vqa_model.{k}"] = v
            elif k.startswith("obs_extractor."):
                mapped[f"vqa_model.{k}"] = v
            elif k.startswith("memory."):
                mapped[f"vqa_model.{k}"] = v

        missing, unexpected = module.load_state_dict(mapped, strict=False)

        critical_prefixes = [
            "vqa_model.visual_encoder.",
            "vqa_model.trajectory_encoder.",
            "vqa_model.presence_estimator.",
            "vqa_model.attn_stats.",
            "vqa_model.memory.",
        ]
        critical_failures = []
        critical_status = []
        for pref in critical_prefixes:
            n_loaded = sum(1 for k in mapped if k.startswith(pref))
            n_module = sum(
                1 for n, _ in module.named_parameters() if n.startswith(pref)
            )
            if n_module == 0:
                continue
            critical_status.append((pref, n_loaded, n_module))
            if n_loaded == 0:
                critical_failures.append(pref)

        if rank == 0:
            logging.info(f"  Mapped {len(mapped)} keys from Stage 2 checkpoint")
            logging.info(f"  Missing: {len(missing)} keys (projector + LLM expected)")
            logging.info(f"  Unexpected: {len(unexpected)} keys")

            # Sanity check: make sure the visual pipeline modules actually
            # received their weights from the checkpoint. If a module is
            # entirely missing here, it stays randomly initialized and the
            # whole Stage-2 pipeline silently produces garbage.
            for pref, n_loaded, n_module in critical_status:
                if n_loaded == 0:
                    logging.error(
                        f"  !! NO WEIGHTS loaded for {pref}* "
                        f"({n_module} params will remain RANDOMLY INITIALIZED). "
                        f"Check your Stage-2 ckpt key prefixes."
                    )
                else:
                    logging.info(
                        f"  OK: {pref}* loaded {n_loaded} keys "
                        f"(module has {n_module} params)"
                    )
        if critical_failures:
            raise RuntimeError(
                "Stage-2 checkpoint is missing critical modules: "
                + ", ".join(critical_failures)
            )

    # Build data
    data_cfg = cfg.get("data", {})
    tokenizer = module.tokenizer
    collator = Stage3Collator(pad_token_id=tokenizer.pad_token_id)

    scene_cut_cfg = data_cfg.get("scene_cut", {})
    _scene_cut_kwargs = dict(
        scene_cut_enabled=scene_cut_cfg.get("enable", True),
        scene_cut_method=scene_cut_cfg.get("method", "hsv_bhattacharyya"),
        scene_cut_threshold=scene_cut_cfg.get("threshold", 0.35),
        scene_cut_h_bins=scene_cut_cfg.get("h_bins", 50),
        scene_cut_s_bins=scene_cut_cfg.get("s_bins", 60),
    )

    train_dataset = VideoChatGPTQADataset(
        annotation_file=data_cfg.get("train_annotation"),
        video_dir=data_cfg.get("video_dir"),
        tokenizer=tokenizer,
        video_token_id=module.video_token_id,
        num_frames=data_cfg.get("num_frames", 100),
        image_size=data_cfg.get("image_size", 384),
        max_length=data_cfg.get("max_length", 512),
        system_prompt=data_cfg.get("system_prompt", "You are a helpful assistant."),
        max_retries=data_cfg.get("sample_max_retries", 3),
        **_scene_cut_kwargs,
    )

    val_annotation = data_cfg.get("val_annotation")
    val_dataset = None
    if val_annotation and os.path.exists(val_annotation):
        val_dataset = VideoChatGPTQADataset(
            annotation_file=val_annotation,
            video_dir=data_cfg.get("video_dir"),
            tokenizer=tokenizer,
            video_token_id=module.video_token_id,
            num_frames=data_cfg.get("num_frames", 100),
            image_size=data_cfg.get("image_size", 384),
            max_length=data_cfg.get("max_length", 512),
            system_prompt=data_cfg.get("system_prompt", "You are a helpful assistant."),
            max_retries=data_cfg.get("sample_max_retries", 3),
            **_scene_cut_kwargs,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=data_cfg.get("batch_size", 4),
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 4),
        collate_fn=collator,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=data_cfg.get("val_batch_size", 2),
            shuffle=False,
            num_workers=data_cfg.get("num_workers", 4),
            collate_fn=collator,
            pin_memory=True,
        )

    trainer_cfg = cfg.get("trainer", {})

    if rank == 0:
        logging.info("=" * 70)
        logging.info("Stage 3: Video QA Fine-tuning")
        logging.info("=" * 70)
        num_slots = module.num_slots
        proj = module.vqa_model.projector
        patch_proj = getattr(module.vqa_model, "patch_projector", None)
        use_patch = patch_proj is not None
        M = proj.max_objects
        J = proj.num_segments
        n_obj_tok = M * (1 + J)
        n_patch_tok = patch_proj.num_patch_tokens if use_patch else 0
        n_total_tok = n_obj_tok + n_patch_tok

        total_p = sum(p.numel() for p in module.parameters())
        train_p = sum(p.numel() for p in module.parameters() if p.requires_grad)
        obj_proj_p = sum(p.numel() for p in proj.parameters())
        patch_proj_p = (
            sum(p.numel() for p in patch_proj.parameters()) if use_patch else 0
        )
        lora_p = sum(
            p.numel()
            for n, p in module.named_parameters()
            if p.requires_grad and "lora_" in n
        )

        logging.info(f"SA slots K={num_slots}, max_objects M={M}, segments J={J}")
        logging.info(
            f"Patch bypass: {use_patch}"
            + (
                f" ({cfg.get('projector', {}).get('patch_num_frames', 4)} frames × "
                f"{cfg.get('projector', {}).get('patch_grid_size', 4)}×"
                f"{cfg.get('projector', {}).get('patch_grid_size', 4)} grid)"
                if use_patch
                else ""
            )
        )
        logging.info(f"Object tokens: {M} ID + {J}×{M} state = {n_obj_tok}")
        if use_patch:
            logging.info(f"Patch tokens: {n_patch_tok}")
        logging.info(
            f"Visual tokens per video (LLM splice): {n_total_tok}"
            + (
                f" = {n_obj_tok} object + {n_patch_tok} patch"
                if use_patch
                else ""
            )
        )
        logging.info(f"Params: {total_p / 1e6:.1f}M total, {train_p / 1e6:.1f}M trainable")
        logging.info(f"  Object projector trainable: {obj_proj_p:,}")
        if use_patch:
            logging.info(f"  Patch projector trainable: {patch_proj_p:,}")
        logging.info(
            f"  Projector trainable (total): {obj_proj_p + patch_proj_p:,}"
        )
        logging.info(f"  LoRA trainable params: {lora_p:,}")
        logging.info(f"Train samples: {len(train_dataset)}")
        if val_dataset is not None:
            logging.info(f"Val samples: {len(val_dataset)}")
        logging.info("=" * 70)

    ckpt_dir = output_dir / "checkpoints"
    # Keep periodic step snapshots separate from epoch/last.ckpt so cleanup only
    # touches intra-epoch files (same dir as epoch ckpt was confusing + fragile).
    step_snap_dir = ckpt_dir / "step_snapshots"
    step_snap_dir.mkdir(parents=True, exist_ok=True)

    save_every_steps = int(trainer_cfg.get("save_every_steps", 500))

    # Lightning 2.x: ModelCheckpoint(save_on_train_epoch_end=None) uses a heuristic
    # that returns False when ``trainer.check_val_every_n_epoch != 1`` or when
    # validation is wired in a non-default way — with no val loader that can
    # silently skip *all* epoch-end saves. Stage 2 always has val + a single
    # epoch callback, so it never hits this. Here we pin explicit semantics.
    epoch_save_on_train_end = True if val_loader is None else None

    epoch_ckpt = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="epoch{epoch:02d}-loss{val/loss:.4f}" if val_loader else "epoch{epoch:02d}",
        save_top_k=-1,
        monitor="val/loss" if val_loader else None,
        mode="min",
        save_last=True,
        save_on_train_epoch_end=epoch_save_on_train_end,
        auto_insert_metric_name=False,
    )

    # Intra-epoch snapshots: ``save_every_steps`` = every N **micro-batches** on rank 0
    # (same cadence as tqdm), not Lightning ``global_step``. See ``MicroBatchPeriodicCheckpointCallback``.
    micro_ckpt = MicroBatchPeriodicCheckpointCallback(
        every_n_micro_batches=save_every_steps,
        dirpath=step_snap_dir,
        filename_prefix="step",
    )

    log_every = int(trainer_cfg.get("log_every_n_steps", 50))

    callbacks = [
        epoch_ckpt,
        micro_ckpt,
        LearningRateMonitor(logging_interval="step"),
        TrainFileLogEveryNStepsCallback(log_every_n_steps=log_every),
        EpochProgressCallback(),
        StepCheckpointCleanupCallback(checkpoint_dir=step_snap_dir, step_prefix="step"),
    ]

    if rank == 0:
        logging.info(
            f"Checkpoint layout: epoch + last.ckpt → {ckpt_dir} | "
            f"step snapshots every {save_every_steps} micro-batches (rank 0) → {step_snap_dir} "
            f"(cleaned each epoch end)"
        )

    loggers = [
        TensorBoardLogger(save_dir=str(output_dir), name="tensorboard", default_hp_metric=False),
        CSVLogger(save_dir=str(output_dir), name="csv_logs"),
    ]

    strategy = "auto" if args.devices <= 1 else (
        args.strategy if args.strategy != "auto" else "ddp_find_unused_parameters_true"
    )

    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        strategy=strategy,
        max_epochs=trainer_cfg.get("max_epochs", 3),
        precision=args.precision,
        default_root_dir=str(output_dir),
        log_every_n_steps=log_every,
        gradient_clip_val=trainer_cfg.get("gradient_clip_val", 1.0),
        accumulate_grad_batches=trainer_cfg.get("accumulate_grad_batches", 1),
        check_val_every_n_epoch=int(trainer_cfg.get("check_val_every_n_epoch", 1)),
        callbacks=callbacks,
        logger=loggers,
        enable_checkpointing=True,
        enable_progress_bar=False,
        num_sanity_val_steps=2 if val_loader else 0,
    )

    trainer.fit(
        module,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=args.resume_from,
    )

    if trainer.is_global_zero:
        logging.info("=" * 70)
        logging.info("Stage 3 training completed!")
        logging.info("=" * 70)


if __name__ == "__main__":
    main()
