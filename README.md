# SlotNarrative

Training and evaluation code for persistent object narratives and the typed identity/state interface.

## Environment

Use Python 3.10 or 3.11 on Linux with a CUDA-capable GPU. Install the dependencies from the package root.

```bash
python -m pip install -r requirements.txt
```

The video loader supports OpenCV through the included dependency. It also supports Decord when installed separately. The paper configuration processes 100 frames at 384 × 384 resolution and uses frozen SigLIP-SO400M and Qwen2-7B-Instruct. GPU memory requirements depend on batch size and precision. The paper uses two A800 GPUs. Adjust the batch size and gradient accumulation for the available hardware.

## Models and data

The configurations use the public model identifiers `google/siglip-so400m-patch14-384` and `Qwen/Qwen2-7B-Instruct`. Hugging Face loads these weights on demand. For offline use, set `model.vision_encoder.checkpoint` in all three configurations and `llm.model_name` in the Stage-3 configuration to local model directories.

Prepare the ActivityNet videos and VideoInstruct-100K annotations. Put the training videos in `datasets/videoinstruct/videos`, or update `data.video_dir` in each configuration. Stage I and Stage II read videos from that directory. Stage III reads a JSON array of instruction pairs from `data.train_annotation`.

```json
[
  {"video_id": "example_video", "q": "What happens in the video?", "a": "A person opens a door."}
]
```

The loader resolves `example_video.mp4` or `v_example_video.mp4`, with AVI, MKV, and WebM extensions also supported. Each instruction pair has `video_id`, `q`, and `a` fields. An optional preparation command filters missing or unreadable videos from annotations in this format.

```bash
python scripts/filter_video_chatgpt.py \
  --input_json datasets/videoinstruct/VideoInstruct_Dataset.json \
  --video_dir datasets/videoinstruct/videos \
  --output_json datasets/videoinstruct/train_100k.json \
  --check_readable
```

## Training

Run commands from the package root. Each stage writes checkpoints under its output directory. Use the actual checkpoint filenames produced by the preceding command.

```bash
python scripts/train_slotnarrative_stage1.py \
  --config configs/slotnarrative_stage1.yaml \
  --output_dir outputs/stage1 \
  --devices 2 --precision bf16-mixed \
  --strategy ddp_find_unused_parameters_true

python scripts/train_stage2.py \
  --config configs/stage2_real_video.yaml \
  --load_from outputs/stage1/checkpoints/last.ckpt \
  --output_dir outputs/stage2 \
  --devices 2 --precision bf16-mixed \
  --strategy ddp_find_unused_parameters_true

python scripts/train_stage3_vqa.py \
  --config configs/stage3_vqa.yaml \
  --stage2_checkpoint outputs/stage2/checkpoints/last.ckpt \
  --output_dir outputs/stage3 \
  --devices 2 --precision bf16-mixed \
  --strategy ddp_find_unused_parameters_true
```

Stage I trains the adapter, slots, predictor, and reconstruction components. Stage II freezes these components and trains trajectory and presence estimation. Stage III freezes the visual pipeline and language model, then trains the token interface. `--resume_from` restores a Lightning training checkpoint. The supplied configurations specify the training schedules and optimizer settings. Training/validation splitting in the visual-stage loader follows its configured `data.val_ratio`. Stage III uses a separate validation annotation file only when `data.val_annotation` is set.

## VideoQA evaluation

Use the official test videos and annotations for MSVD-QA, MSRVTT-QA, and ActivityNet-QA. The evaluator accepts `--dataset msvd`, `--dataset msrvtt`, or `--dataset activitynet`. ActivityNet-QA question and answer files are paired by question ID when `test_q.json` and `test_a.json` are in the same directory. A Stage-3 Lightning checkpoint contains the frozen visual encoder and trained interface.

```bash
python scripts/eval_videollava_qa.py \
  --config configs/stage3_vqa.yaml \
  --stage3_checkpoint outputs/stage3/checkpoints/last.ckpt \
  --dataset activitynet \
  --qa_file datasets/activitynet/test_q.json \
  --video_dir datasets/activitynet/videos \
  --output_file outputs/activitynet_predictions.jsonl \
  --num_frames 100 --image_size 384 --max_new_tokens 64 \
  --device cuda:0 --batch_size 1
```

Predictions contain the question ID, question, reference answer, and generated answer. The default `--answer_style none` uses the original question. `--shard_id` and `--num_shards` support independent evaluation workers, and existing predictions can be skipped when resuming.

## Answer scoring

The scoring script uses the Video-ChatGPT judge prompt, returning correctness and a score from 0 to 5. Provide the API credential through `OPENAI_API_KEY` in your own environment. `OPENAI_BASE_URL` can select a compatible endpoint. Select an available judge with `--model`; the original evaluation used `gpt-3.5-turbo`. A different judge changes the evaluation protocol and should be reported with the results.

```bash
python scripts/score_open_ended_qa.py \
  --input outputs/activitynet_predictions.jsonl \
  --output outputs/activitynet_scores.jsonl \
  --model gpt-3.5-turbo --resume
```

The script writes per-question verdicts and aggregate accuracy/score summaries. Model weights, videos, annotations, and API credentials are supplied by the user.

## Attribution

The implementation uses recurrent Slot Attention and SlotContrast, DINOSAUR-style feature reconstruction, and an SRL-inspired objective. Source comments identify the corresponding public implementations. Frozen backbones are SigLIP and Qwen2. Video instruction data and the answer-judging protocol follow Video-ChatGPT.
