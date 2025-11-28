#!/bin/bash
# IC-FCRN Evaluation Script
# Evaluate trained IC-FCRN model on test set

echo "=========================================="
echo "  IC-FCRN Evaluation Script"
echo "=========================================="
echo ""

# Configuration
CHECKPOINT="./runs_ic_fcrn/best_model.pth"
DATASET_DIR="../datasets/picked_meat_crystal"
SPLIT_FILE="../datasets/picked_meat_crystal_splits.json"
OUTPUT_DIR="./eval_results"
INPUT_SIZE=512
SCALING_FACTOR=100.0

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "Error: Checkpoint not found: $CHECKPOINT"
    echo "Please specify the correct checkpoint path"
    echo "Usage: ./run_evaluation.sh [checkpoint_path]"
    exit 1
fi

# Use provided checkpoint if given
if [ ! -z "$1" ]; then
    CHECKPOINT="$1"
    echo "Using checkpoint: $CHECKPOINT"
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "Evaluation Configuration:"
echo "  Checkpoint: $CHECKPOINT"
echo "  Dataset: $DATASET_DIR"
echo "  Split File: $SPLIT_FILE"
echo "  Output Dir: $OUTPUT_DIR"
echo ""

# Run evaluation
python evaluate_ic_fcrn.py \
    --checkpoint "$CHECKPOINT" \
    --dataset_dir "$DATASET_DIR" \
    --split_file "$SPLIT_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --input_size $INPUT_SIZE \
    --scaling_factor $SCALING_FACTOR \
    --visualize \
    --num_vis 10 \
    --device auto

echo ""
echo "=========================================="
echo "  Evaluation Completed!"
echo "  Results saved to: $OUTPUT_DIR"
echo "=========================================="

