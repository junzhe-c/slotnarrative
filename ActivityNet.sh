#!/bin/bash
# ActivityNet-QA eval: 2 GPUs via data sharding (one model copy per GPU).
# Tune BATCH_SIZE if a single GPU has headroom (7B + 100 frames is tight).
set -e

NUM_GPUS=2
BATCH_SIZE=8
OUT_DIR=outputs/eval_epoch2_pooledid
RESUME=${RESUME:-0}
mkdir -p "$OUT_DIR"

if [[ "$RESUME" != "1" ]] && compgen -G "$OUT_DIR/activitynet_shard*.jsonl" > /dev/null; then
    echo "ERROR: existing shard files found in $OUT_DIR." >&2
    echo "Use a fresh OUT_DIR, or set RESUME=1 only for the same checkpoint run." >&2
    exit 1
fi

COMMON_ARGS=(
    --config configs/stage3_vqa.yaml
    --stage3_checkpoint outputs/stage3_pooledid/checkpoints/epoch02.ckpt
    --dataset activitynet
    --qa_file /root/autodl-tmp/Activitynet_Zero_Shot_QA/test_q.json
    --video_dir /root/autodl-tmp/Activitynet_Zero_Shot_QA/all_test
    --batch_size "$BATCH_SIZE"
    --num_shards "$NUM_GPUS"
)
if [[ -n "${STAGE2_CONFIG:-}" ]]; then
    COMMON_ARGS+=(--stage2_config "$STAGE2_CONFIG")
fi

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

by_qid = {}
for row in rows:
    qid = str(row["question_id"])
    if qid in by_qid:
        raise RuntimeError(
            f"Duplicate question_id {qid} across shard outputs. "
            "Use a fresh OUT_DIR when changing checkpoints or eval settings."
        )
    by_qid[qid] = row

qa_file = Path("/root/autodl-tmp/Activitynet_Zero_Shot_QA/test_q.json")
expected = {str(r["question_id"]) for r in json.loads(qa_file.read_text())}
missing = expected - set(by_qid)
extra = set(by_qid) - expected
if missing or extra:
    raise RuntimeError(
        f"Incomplete ActivityNet eval: expected={len(expected)} got={len(by_qid)} "
        f"missing={len(missing)} extra={len(extra)}"
    )

rows = list(by_qid.values())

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
