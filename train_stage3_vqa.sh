#!/bin/bash
# =============================================================================
# Stage 3: Video QA Fine-tuning with Typed Object Tokens
# =============================================================================
#
# Trainable: Projector (Project_id + Project_state + type embeddings) + LLM LoRA
# Frozen: SigLIP + Adapter + SA + Decoder + TrajectoryEncoder + Presence + Memory
#
# Aligned with reference: 3 epochs, lr=2e-5, effective batch=40, cosine
# =============================================================================

set -e

export CUDA_VISIBLE_DEVICES=0,1

# Redirect tmp dirs to data disk so Lightning's atomic ckpt save (which stages
# the full ckpt via tempfile.mkstemp before shutil.move) doesn't blow up the
# 30G system disk. 8B-scale ckpts can be 15-30GB each.
export TMPDIR=/root/autodl-tmp/tmp
export TEMP=$TMPDIR
export TMP=$TMPDIR
mkdir -p "$TMPDIR"

python scripts/train_stage3_vqa.py \
    --config configs/stage3_vqa.yaml \
    --stage2_config configs/stage2_real_video.yaml \
    --stage2_checkpoint outputs/stage2_real/checkpoints/best.ckpt \
    --output_dir ./outputs/stage3_pooledid \
    --devices 2 \
    --precision bf16-mixed \
    --strategy ddp_find_unused_parameters_true \
    "$@"
