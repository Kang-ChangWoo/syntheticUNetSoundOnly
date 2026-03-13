#!/bin/bash
# Testing script: AudioDepthFOA V2 (Joint Depth + SH Order-5 prediction)
# - SH order 5 (36 coefficients): 4 guided (FOA) + 32 learned (HOA)
# - SH5 reconstruction before histogram plotting
# Usage: bash scripts/test_foa_v2.sh [extra hydra overrides...]

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ss

cd "$PROJECT_DIR"

export PYTHONUNBUFFERED=1

# --- Performance tuning (multi-GPU) ---
export CUDA_VISIBLE_DEVICES=0,1
export CUDA_LAUNCH_BLOCKING=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_CUDNN_V8_API_ENABLED=1
export CUDNN_BENCHMARK=1
export NVIDIA_TF32_OVERRIDE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

mkdir -p "$PROJECT_DIR/outputs"
LOG_FILE="$PROJECT_DIR/outputs/test_foa_v2_$(date +%Y%m%d_%H%M%S).log"

echo "=========================================="
echo "Testing: AudioDepthFOA V2 (SH Order 5)"
echo "Log: $LOG_FILE"
echo "=========================================="

python3 utils/test_foa_v2.py \
    mode=test \
    mode.experiment_name=audio_depth_foa_v2_echoes_erp_v1 \
    mode.train_batch_size=64 \
    mode.checkpoints=best \
    mode.batch_size=16 \
    mode.learning_rate=0.001 \
    mode.optimizer=AdamW \
    mode.vis_every=100 \
    mode.hist_every=500 \
    mode.num_threads=32 \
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
    dataset.use_ambisonic=True \
    model=audio_depth_foa_v2 \
    model.generator=unet_256 \
    model.proj_dim=128 \
    model.foa_dim=4 \
    model.sh_order=5 \
    model.scale_shift_hidden=256 \
    model.scale_shift_layers=4 \
    "$@" 2>&1 | tee "$LOG_FILE"

echo "=========================================="
echo "Testing complete!"
echo "Log saved to: $LOG_FILE"
echo "=========================================="
