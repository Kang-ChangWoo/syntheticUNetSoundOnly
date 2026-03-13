#!/bin/bash
# Training script: SH-Bridge Knowledge Distillation (Audio + Visual)
# Usage: bash scripts/train_kd.sh [extra hydra overrides...]

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ss

cd "$PROJECT_DIR"

export PYTHONUNBUFFERED=1

mkdir -p "$PROJECT_DIR/outputs"
LOG_FILE="$PROJECT_DIR/outputs/train_kd_$(date +%Y%m%d_%H%M%S).log"

# --- Performance tuning (multi-GPU) ---
export CUDA_VISIBLE_DEVICES=8,9
export CUDA_LAUNCH_BLOCKING=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_CUDNN_V8_API_ENABLED=1
export CUDNN_BENCHMARK=1
export NVIDIA_TF32_OVERRIDE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

echo "=========================================="
echo "Training: SH-Bridge Knowledge Distillation"
echo "Audio branch: spec -> SH coeffs -> depth"
echo "Visual branch: RGB -> SH coeffs -> depth"
echo "Log: $LOG_FILE"
echo "=========================================="

python3 utils/train_kd.py \
    mode.mode=train \
    mode.experiment_name=kd_sh_bridge_v1 \
    mode.batch_size=16 \
    mode.epochs=80 \
    mode.learning_rate=0.001 \
    mode.optimizer=AdamW \
    mode.use_l1=True \
    mode.use_silog=False \
    mode.use_gradient=False \
    mode.use_berhu=True \
    mode.use_ssim=False \
    mode.w_l1=1.0 \
    mode.w_silog=0.5 \
    mode.w_gradient=0.5 \
    mode.w_berhu=0.5 \
    mode.w_ssim=0.5 \
    mode.validation=True \
    mode.validation_iter=5 \
    mode.saving_checkpoints=10 \
    mode.shuffle=True \
    mode.num_threads=16 \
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
    model=kd_sh_bridge \
    model.generator=unet_256 \
    "$@" 2>&1 | tee "$LOG_FILE"

echo "=========================================="
echo "Training complete!"
echo "Log saved to: $LOG_FILE"
echo "=========================================="
