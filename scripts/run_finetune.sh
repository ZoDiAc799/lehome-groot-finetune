#!/bin/bash
# Fine-tune GR00T N1.6 on the LeHome garment folding dataset.
#
# Usage: bash scripts/run_finetune.sh [--max-steps N] [--batch-size N]
#
# Prerequisites:
#   1. Dataset converted to v2.1 at data/converted/four_types_v21/
#   2. Stats generated with gr00t/data/stats.py
#   3. GR00T model weights at nvidia/GR00T-N1.6-3B (auto-downloaded from HF)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
GROOT_DIR="/home/ubuntu/Isaac-GR00T"

# Defaults (override via env or CLI)
DATASET_PATH="${DATASET_PATH:-$PROJECT_DIR/data/converted/four_types_v21}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/outputs/groot_lehome_v1}"
MAX_STEPS="${MAX_STEPS:-10000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
SAVE_STEPS="${SAVE_STEPS:-2000}"
NUM_GPUS="${NUM_GPUS:-1}"

echo "=== GR00T N1.6 Fine-tuning for LeHome ==="
echo "Dataset:  $DATASET_PATH"
echo "Output:   $OUTPUT_DIR"
echo "Steps:    $MAX_STEPS"
echo "Batch:    $BATCH_SIZE"
echo "LR:       $LEARNING_RATE"
echo "GPUs:     $NUM_GPUS"
echo ""

# Validate dataset exists
if [ ! -f "$DATASET_PATH/meta/modality.json" ]; then
    echo "ERROR: modality.json not found in $DATASET_PATH/meta/"
    echo "Run the conversion script first: python scripts/convert_lehome_to_groot.py"
    exit 1
fi

if [ ! -f "$DATASET_PATH/meta/relative_stats.json" ]; then
    echo "WARNING: relative_stats.json not found. Generating stats..."
    cd "$GROOT_DIR"
    python gr00t/data/stats.py "$DATASET_PATH" NEW_EMBODIMENT
    cd "$PROJECT_DIR"
fi

# Launch fine-tuning
cd "$GROOT_DIR"

CUDA_VISIBLE_DEVICES=0 uv run python \
    gr00t/experiment/launch_finetune.py \
    --base-model-path nvidia/GR00T-N1.6-3B \
    --dataset-path "$DATASET_PATH" \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path "$PROJECT_DIR/configs/so101_bimanual_config.py" \
    --num-gpus "$NUM_GPUS" \
    --output-dir "$OUTPUT_DIR" \
    --max-steps "$MAX_STEPS" \
    --save-steps "$SAVE_STEPS" \
    --save-total-limit 5 \
    --global-batch-size "$BATCH_SIZE" \
    --learning-rate "$LEARNING_RATE" \
    --tune-projector \
    --tune-diffusion-model \
    --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
    --dataloader-num-workers 4

echo ""
echo "=== Fine-tuning complete! ==="
echo "Checkpoints saved to: $OUTPUT_DIR"
echo ""
echo "Next: Run open-loop eval:"
echo "  python $GROOT_DIR/gr00t/eval/open_loop_eval.py \\"
echo "    --dataset-path $DATASET_PATH \\"
echo "    --embodiment-tag NEW_EMBODIMENT \\"
echo "    --model-path $OUTPUT_DIR/checkpoint-XXXXX \\"
echo "    --traj-ids 0 1 2 --action-horizon 16"
