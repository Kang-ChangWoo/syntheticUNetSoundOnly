#!/bin/bash
# Testing script: evaluate trained model and generate visualizations
# Usage: bash scripts/test.sh [extra hydra overrides...]
#
# Examples:
#   bash scripts/test.sh                                        # default (every 100th vis)
#   bash scripts/test.sh mode.vis_every=-1                      # visualize all samples
#   bash scripts/test.sh mode.vis_every=0                       # skip visualization
#   bash scripts/test.sh mode.checkpoints=10                    # specific epoch
#   bash scripts/test.sh mode.eval_on=val                       # evaluate on val set
#   bash scripts/test.sh +mode.experiment_name_full=my_run      # full checkpoint dir name

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Activate conda environment
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ss

cd "$PROJECT_DIR"

# Disable Python output buffering so logs appear in real-time
export PYTHONUNBUFFERED=1

# --- GPU config ---
export CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

# Create outputs dir and set log file with timestamp
mkdir -p "$PROJECT_DIR/outputs"
LOG_FILE="$PROJECT_DIR/outputs/test_$(date +%Y%m%d_%H%M%S).log"

echo "=========================================="
echo "Testing: UNet Baseline"
echo "Input:  Binaural echoes (spectrogram)"
echo "Output: ERP depth (256x512)"
echo "Dataset: /root/storage/matterport3d"
echo "Log: $LOG_FILE"
echo "=========================================="
#best
python3 utils/test.py \
    mode=test \
    mode.experiment_name=soundspaces_echoes_erp_v9_0310data \
    mode.train_batch_size=128 \
    mode.checkpoints=best\
    mode.batch_size=64 \
    mode.learning_rate=0.001 \
    mode.optimizer=AdamW \
    mode.vis_every=100 \
    mode.num_threads=4 \
    dataset.name=soundspaces \
    dataset.dataset_dir=/root/storage/matterport3d_0303renew \
    'dataset.split_ratio=[0.8,0.1,0.1]' \
    dataset.split_seed=42 \
    dataset.input_type=echoes \
    dataset.audio_format=spectrogram \
    dataset.depth_type=erp \
    dataset.preprocess=resize \
    dataset.depth_norm=True \
    'dataset.images_size=[256,512]' \
    dataset.min_depth=0.01 \
    dataset.max_depth=10.0 \
    model.name=unet_baseline \
    model.generator=unet_256 \
    "$@" 2>&1 | tee "$LOG_FILE"

echo "=========================================="
echo "Testing complete!"
echo "Log saved to: $LOG_FILE"
echo "=========================================="
