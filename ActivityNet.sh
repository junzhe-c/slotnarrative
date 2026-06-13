#!/bin/bash
# ActivityNet-QA eval: 2 GPUs via data sharding (one model copy per GPU).
# Tune BATCH_SIZE if a single GPU has headroom (7B + 100 frames is tight).
set -e

NUM_GPUS=2
BATCH_SIZE=8
OUT_DIR=outputs/eval_epoch2_pooledid
mkdir -p "$OUT_DIR"

COMMON_ARGS=(
    --config configs/stage3_vqa.yaml
    --stage3_checkpoint outputs/stage3_pooledid/checkpoints/epoch02.ckpt
    --dataset activitynet
    --qa_file /root/autodl-tmp/Activitynet_Zero_Shot_QA/test_q.json
    --video_dir /root/autodl-tmp/Activitynet_Zero_Shot_QA/all_test
    --batch_size "$BATCH_SIZE"
    --num_shards "$NUM_GPUS"
)

PIDS=()
for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=$SHARD python scripts/eval_videollava_qa.py \
        "${COMMON_ARGS[@]}" \
        --device cuda:0 \
        --shard_id "$SHARD" \
        --output_file "${OUT_DIR}/activitynet_shard${SHARD}.jsonl" &
    PIDS+=($!)
done

for PID in "${PIDS[@]}"; do
    wait "$PID"
done

python - <<'PY'
import json
from pathlib import Path

out_dir = Path("outputs/eval_epoch2_pooledid")
shards = sorted(out_dir.glob("activitynet_shard*.jsonl"))
rows = []
for p in shards:
    rows.extend(json.loads(line) for line in p.read_text().splitlines() if line.strip())

def sort_key(r):
    qid = r["question_id"]
    return (0, int(qid)) if str(qid).isdigit() else (1, str(qid))

rows.sort(key=sort_key)
out = out_dir / "activitynet.jsonl"
with out.open("w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"Merged {len(rows)} lines from {len(shards)} shards -> {out}")
PY
