#!/bin/bash
# IC-FCRN Training Script
# Quick start script for training IC-FCRN on picked_meat_crystal dataset

# Fix OpenBLAS thread issues and process limits
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
ulimit -u 2000  # Increase process limit

echo "=========================================="
echo "  IC-FCRN Training Script"
echo "  Dataset: picked_meat_crystal"
echo "=========================================="
echo ""

# GPU Configuration
# Set GPU_ID to specify which GPU to use (default: 0)
# Usage: GPU_ID=1 bash run_train.sh
# Or for multiple GPUs: GPU_ID=0,1 bash run_train.sh
GPU_ID=${GPU_ID:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID

# Configuration
DATASET_DIR="../datasets/picked_meat_crystal"
SPLIT_FILE="../datasets/picked_meat_crystal/picked_meat_crystal_splits.json"
MODEL="IC_FCRN"
BATCH_SIZE=4  # Reduced to 4 to fit in 22GB GPU memory
INPUT_SIZE=512
EPOCHS=1000
LR=5e-5  # Reduced learning rate for better convergence
SAVE_DIR="./runs_ic_fcrn"
SCHEDULER="cosine"  # Use cosine annealing

# GPU Memory optimization
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Check if dataset exists
if [ ! -d "$DATASET_DIR" ]; then
    echo "Error: Dataset directory not found: $DATASET_DIR"
    exit 1
fi

# Check if split file exists
if [ ! -f "$SPLIT_FILE" ]; then
    echo "Warning: Split file not found: $SPLIT_FILE"
    echo "Will use automatic data splitting"
    SPLIT_FILE=""
else
    echo "Using split file: $SPLIT_FILE"
fi

# Check if GPU is available
if python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
    GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())")
    GPU_NAME=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
    echo "GPU detected: $GPU_NAME"
    echo "Available GPUs: $GPU_COUNT"
    echo "Using GPU(s): $GPU_ID (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
    DEVICE="cuda"
else
    echo "Warning: No GPU detected, using CPU (training will be very slow)"
    DEVICE="cpu"
fi

echo ""
echo "Training Configuration:"
echo "  Model: $MODEL"
echo "  Dataset: $DATASET_DIR"
echo "  Batch Size: $BATCH_SIZE"
echo "  Input Size: $INPUT_SIZE"
echo "  Epochs: $EPOCHS"
echo "  Learning Rate: $LR"
echo "  Device: $DEVICE"
echo "  GPU ID: $GPU_ID"
echo ""

# Start training (always uses precomputed density maps)
if [ -z "$SPLIT_FILE" ]; then
    # Without split file
    python train_ic_fcrn.py \
        --dataset_dir "$DATASET_DIR" \
        --model "$MODEL" \
        --batch_size $BATCH_SIZE \
        --input_size $INPUT_SIZE \
        --epochs $EPOCHS \
        --lr $LR \
        --save_dir "$SAVE_DIR" \
        --device "$DEVICE" \
        --scheduler "$SCHEDULER" \
        --use_focal_loss \
        --conf_weight 1.0 \
        --count_weight 0.2 \
        --eval_freq 5 \
        --save_freq 25 \
        --num_workers 4 \
        --warmup_epochs 5 \
        --min_lr 1e-7
else
    # With split file
    python train_ic_fcrn.py \
        --dataset_dir "$DATASET_DIR" \
        --split_file "$SPLIT_FILE" \
        --model "$MODEL" \
        --batch_size $BATCH_SIZE \
        --input_size $INPUT_SIZE \
        --epochs $EPOCHS \
        --lr $LR \
        --save_dir "$SAVE_DIR" \
        --device "$DEVICE" \
        --scheduler "$SCHEDULER" \
        --use_focal_loss \
        --conf_weight 1.0 \
        --count_weight 0.2 \
        --eval_freq 5 \
        --save_freq 25 \
        --num_workers 4 \
        --warmup_epochs 5 \
        --min_lr 1e-7
fi

echo ""
echo "=========================================="
echo "  Training Completed!"
echo "=========================================="

