#!/bin/bash
# =============================================================================
# Stage 1 ablation runner: train one config, then run the diagnostic on its
# resulting checkpoint.
#
# Usage:
#   ./scripts/run_stage1_ablation.sh A1 [extra_train_args...]
#
# The script expects:
#   configs/stage1_ablation_${TAG}.yaml or
#   configs/stage1_ablation_${TAG_lower}.yaml
# It writes:
#   outputs/stage1_ablation_${TAG_lower}/checkpoints/last.ckpt
#   outputs/stage1_ablation_${TAG_lower}/diag/   (slot_position_stats.csv,
#                                                  batch_summary.{txt,json})
# =============================================================================

set -e

if [ -z "$1" ]; then
    echo "Usage: $0 <tag> [extra_train_args...]"
    echo "  tag is one of:"
    echo "    A1, A2, A3, A4    (architecture ablation 5k step runs)"
    echo "    B1                (verify long-step: pure L_recon 30k)"
    echo "    B2                (verify L_reg only)"
    echo "    B3                (verify L_CL only)"
    echo "    B4                (verify L_SC only)"
    echo "    PHASEB            (legacy full 100k recipe)"
    echo "    ROUTEC            (Route C: no L_reg, delayed L_CL, L_SC w/ batch_contrast)"
    echo "    ROUTEC_ROLLBACK   (resume Route C from before_lsc milestone, no L_SC)"
    echo "    ROUTEC_RESCUE     (from-scratch 20k: L_rec warmup -> weak L_reg -> weak L_CL)"
    exit 1
fi

RAW_TAG="$1"
shift
TAG_LOWER=$(echo "$RAW_TAG" | tr '[:upper:]' '[:lower:]')

if [ "$TAG_LOWER" = "phaseb" ]; then
    CONFIG="configs/stage1_phaseB_recipe.yaml"
    OUTPUT_DIR="outputs/stage1_phaseB"
elif [ "$TAG_LOWER" = "routec" ]; then
    CONFIG="configs/stage1_routeC.yaml"
    OUTPUT_DIR="outputs/stage1_routeC"
elif [ "$TAG_LOWER" = "routec_rollback" ]; then
    CONFIG="configs/stage1_routeC_rollback_no_lsc.yaml"
    OUTPUT_DIR="outputs/stage1_routeC_rollback"
    # Sanity warn if user forgot --resume_from
    if [[ ! " $* " =~ " --resume_from " ]]; then
        echo "[warn] ROUTEC_ROLLBACK normally requires --resume_from <milestone_before_lsc-stepXXXXXX.ckpt>"
        echo "       e.g.  $0 ROUTEC_ROLLBACK --resume_from outputs/stage1_routeC/checkpoints/milestone_before_lsc-step059999.ckpt"
    fi
elif [ "$TAG_LOWER" = "routec_rescue" ]; then
    CONFIG="configs/stage1_routeC_rescue.yaml"
    OUTPUT_DIR="outputs/stage1_routeC_rescue"
elif [[ "$TAG_LOWER" =~ ^b[1-4]$ ]]; then
    declare -A VERIFY_MAP=(
        ["b1"]="configs/stage1_verify_b1_long_dinosaur.yaml"
        ["b2"]="configs/stage1_verify_b2_lreg_only.yaml"
        ["b3"]="configs/stage1_verify_b3_lcl_only.yaml"
        ["b4"]="configs/stage1_verify_b4_lsc_only.yaml"
    )
    CONFIG="${VERIFY_MAP[$TAG_LOWER]}"
    OUTPUT_DIR="outputs/stage1_verify_${TAG_LOWER}"
else
    declare -A CONFIG_MAP=(
        ["a1"]="configs/stage1_ablation_a1_baseline.yaml"
        ["a2"]="configs/stage1_ablation_a2_decoder.yaml"
        ["a3"]="configs/stage1_ablation_a3_k7.yaml"
        ["a4"]="configs/stage1_ablation_a4_combined.yaml"
    )
    CONFIG="${CONFIG_MAP[$TAG_LOWER]:-}"
    if [ -z "$CONFIG" ]; then
        echo "Unknown tag: $RAW_TAG (expected A1/A2/A3/A4/B1/B2/B3/B4/PHASEB/ROUTEC/ROUTEC_ROLLBACK/ROUTEC_RESCUE)"
        exit 1
    fi
    OUTPUT_DIR="outputs/stage1_ablation_${TAG_LOWER}"
fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

DEVICES=${DEVICES:-2}
VIDEO_DIR=${VIDEO_DIR:-/root/autodl-tmp/ActivityNet_Train_Videos_Video-ChatGPT/activitynet_videos}
DIAG_NUM_VIDEOS=${DIAG_NUM_VIDEOS:-50}
DIAG_NUM_FRAMES=${DIAG_NUM_FRAMES:-24}

echo "============================================================"
echo "Ablation: $RAW_TAG"
echo "Config:   $CONFIG"
echo "Output:   $OUTPUT_DIR"
echo "Devices:  $DEVICES (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo "============================================================"

mkdir -p "$OUTPUT_DIR"

# -------- Phase 1: train --------
python scripts/train_slotnarrative_stage1.py \
    --config "$CONFIG" \
    --output_dir "$OUTPUT_DIR" \
    --devices "$DEVICES" \
    --precision bf16-mixed \
    --strategy ddp_find_unused_parameters_true \
    --seed 42 \
    "$@"

# -------- Phase 2: diagnostic --------
CKPT="$OUTPUT_DIR/checkpoints/last.ckpt"
if [ ! -f "$CKPT" ]; then
    # Fall back to best.ckpt
    CKPT="$OUTPUT_DIR/checkpoints/best.ckpt"
fi
if [ ! -f "$CKPT" ]; then
    echo "[error] No checkpoint found under $OUTPUT_DIR/checkpoints/"
    exit 1
fi

DIAG_DIR="$OUTPUT_DIR/diag"
echo "============================================================"
echo "Running diagnostic on $CKPT -> $DIAG_DIR"
echo "============================================================"

python scripts/visualize_stage1_slot_grid.py \
    --checkpoint "$CKPT" \
    --config "$CONFIG" \
    --video_dir "$VIDEO_DIR" \
    --output_dir "$DIAG_DIR" \
    --stats_only \
    --num_videos "$DIAG_NUM_VIDEOS" \
    --num_frames "$DIAG_NUM_FRAMES"

echo "============================================================"
echo "Done: $RAW_TAG"
echo "  ckpt:    $CKPT"
echo "  stats:   $DIAG_DIR/batch_summary.txt"
echo "============================================================"
