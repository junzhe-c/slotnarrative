#!/bin/bash
# =============================================================================
# SlotNarrative Stage 1 Training Launch Script
# =============================================================================
#
# Usage:
#   ./train_slotnarrative_stage1.sh                              # 使用默认配置，1 GPU
#   ./train_slotnarrative_stage1.sh --devices 2                  # 使用2个GPU
#   ./train_slotnarrative_stage1.sh --resume_from ckpt.ckpt      # 从checkpoint恢复
#   ./train_slotnarrative_stage1.sh --fast_dev_run               # 快速调试
#
# Examples:
#   # 默认训练
#   ./train_slotnarrative_stage1.sh
#
#   # 中断后恢复
#   ./train_slotnarrative_stage1.sh --resume_from outputs/.../checkpoints/last.ckpt
#
#   # 多GPU训练
#   ./train_slotnarrative_stage1.sh --devices 2 --gpus 0,1
#
# =============================================================================

set -e

export CUDA_VISIBLE_DEVICES=0,1
export PYTHONUNBUFFERED=1

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python scripts/train_slotnarrative_stage1.py \
    --config configs/slotnarrative_stage1.yaml \
    --output_dir ./outputs/stage1_8chunk_new \
    --devices 2 \
    --precision bf16-mixed \
    --strategy ddp_find_unused_parameters_true \
    --seed 42 \
    "$@"

