#!/bin/bash
# =============================================================================
# Stage 2 Training Script for Real Videos (Video-ChatGPT 100K)
# =============================================================================
#
# 在 ActivityNet (Video-ChatGPT 100K) 真实视频上进行自监督训练
#
# Usage:
#   ./train_stage2.sh                                      # 默认配置
#   ./train_stage2.sh --pretrain_from ckpt.ckpt            # 从 Stage 1 初始化
#   ./train_stage2.sh --resume_from ckpt.ckpt              # 恢复训练
#   ./train_stage2.sh --fast_dev_run                       # 快速调试
#   ./train_stage2.sh --strategy deepspeed_stage_2_offload # 使用 DeepSpeed 节省显存
#   ./train_stage2.sh --gradient_checkpointing             # 启用梯度检查点节省显存
#
# Memory Optimization Strategies:
#   auto                      - 默认策略
#   ddp                       - 分布式数据并行
#   deepspeed_stage_2         - ZeRO Stage 2 (优化器状态分片)
#   deepspeed_stage_2_offload - ZeRO Stage 2 + CPU Offload (推荐)
#   deepspeed_stage_3         - ZeRO Stage 3 (参数分片)
#   deepspeed_stage_3_offload - ZeRO Stage 3 + CPU Offload (最省显存)
#   --gradient_checkpointing  - 重计算中间激活，节省显存但增加计算时间
#
# Environment Variables:
#   CUDA_VISIBLE_DEVICES: GPU 设备 (default: "0")
#   VIDEO_DIR: 视频目录 (default: "dataset/ActivityNet_Train_Videos_Video-ChatGPT")
#   OUTPUT_DIR: 输出目录 (default: "outputs/stage2")
#   STAGE1_CKPT: Stage 1 checkpoint 路径
#
# =============================================================================

set -e

# =============================================================================
# Configuration
# =============================================================================

# GPU settings
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1"}
DEVICES=${DEVICES:-2}

# Paths
CONFIG=${CONFIG:-"configs/stage2_video_chatgpt.yaml"}
VIDEO_DIR=${VIDEO_DIR:-"ActivityNet_Train_Videos_Video-ChatGPT/activitynet_videos"}
OUTPUT_DIR=${OUTPUT_DIR:-"outputs/stage2"}
STAGE1_CKPT=${STAGE1_CKPT:-""}

# Training settings
PRECISION=${PRECISION:-"16-mixed"}
SEED=${SEED:-42}
STRATEGY=${STRATEGY:-"auto"}  # auto, ddp, deepspeed_stage_2, deepspeed_stage_2_offload, deepspeed_stage_3_offload
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-false}

# =============================================================================
# Parse Arguments
# =============================================================================

EXTRA_ARGS=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --pretrain_from)
            STAGE1_CKPT="$2"
            shift 2
            ;;
        --resume_from)
            EXTRA_ARGS="$EXTRA_ARGS --resume_from $2"
            shift 2
            ;;
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --video_dir)
            VIDEO_DIR="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --devices)
            DEVICES="$2"
            shift 2
            ;;
        --gpus)
            CUDA_VISIBLE_DEVICES="$2"
            shift 2
            ;;
        --precision)
            PRECISION="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --strategy)
            STRATEGY="$2"
            shift 2
            ;;
        --gradient_checkpointing)
            GRADIENT_CHECKPOINTING=true
            shift
            ;;
        --fast_dev_run)
            EXTRA_ARGS="$EXTRA_ARGS --fast_dev_run"
            shift
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

# Add pretrain_from if specified
if [[ -n "$STAGE1_CKPT" ]]; then
    EXTRA_ARGS="$EXTRA_ARGS --pretrain_from $STAGE1_CKPT"
fi

# =============================================================================
# Setup Environment
# =============================================================================

export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1

# Create output directory
mkdir -p $OUTPUT_DIR

# Log file
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$OUTPUT_DIR/train_${TIMESTAMP}.log"

# Note: batch_size and gradient_accumulation_steps are configured in the YAML config file

# =============================================================================
# Print Configuration
# =============================================================================

echo "============================================================"
echo "Stage 2 Training: Real Videos (Video-ChatGPT 100K)"
echo "============================================================"
echo "Config:          $CONFIG"
echo "Video dir:       $VIDEO_DIR"
echo "Output dir:      $OUTPUT_DIR"
echo "Stage 1 ckpt:    ${STAGE1_CKPT:-'(not specified)'}"
echo "Devices:         $DEVICES"
echo "CUDA devices:    $CUDA_VISIBLE_DEVICES"
echo "Precision:       $PRECISION"
echo "Strategy:        $STRATEGY"
echo "Seed:            $SEED"
echo "Extra args:      $EXTRA_ARGS"
echo "Log file:        $LOG_FILE"
echo "============================================================"
echo ""

# Check video directory
if [[ ! -d "$VIDEO_DIR" ]]; then
    echo "ERROR: Video directory not found: $VIDEO_DIR"
    echo "Please download Video-ChatGPT 100K dataset first."
    exit 1
fi

# Count videos
VIDEO_COUNT=$(find "$VIDEO_DIR" -type f \( -name "*.mp4" -o -name "*.avi" -o -name "*.mkv" \) | wc -l)
echo "Found $VIDEO_COUNT videos in $VIDEO_DIR"
echo ""

# =============================================================================
# Run Training
# =============================================================================

# Build command
CMD="python scripts/train_stage2.py \
    --config $CONFIG \
    --video_dir $VIDEO_DIR \
    --output_dir $OUTPUT_DIR \
    --devices $DEVICES \
    --precision $PRECISION \
    --strategy $STRATEGY \
    --seed $SEED"

# Add gradient checkpointing if enabled
if [[ "$GRADIENT_CHECKPOINTING" == "true" ]]; then
    CMD="$CMD --gradient_checkpointing"
fi

# Add extra args
CMD="$CMD $EXTRA_ARGS"

# Run
eval $CMD 2>&1 | tee $LOG_FILE

echo ""
echo "============================================================"
echo "Stage 2 Training completed!"
echo "Output saved to: $OUTPUT_DIR"
echo "Log saved to: $LOG_FILE"
echo "============================================================"
