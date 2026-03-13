#!/bin/bash
# Training script: AudioDepthFOA V3 (Joint Depth + SH Order-7 prediction)
# - SH order 7 (64 coefficients): 4 guided (FOA) + 60 learned (HOA)
# - DeepScaleShift with wider MLP (hidden=256, layers=4)
# - SH7 reconstruction before histogram comparison
# Usage: bash scripts/train_foa_v3.sh [extra hydra overrides...]

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ss

cd "$PROJECT_DIR"

export PYTHONUNBUFFERED=1

mkdir -p "$PROJECT_DIR/outputs"
LOG_FILE="$PROJECT_DIR/outputs/train_foa_v3_$(date +%Y%m%d_%H%M%S).log"

# --- Performance tuning (multi-GPU) ---
export CUDA_VISIBLE_DEVICES=2,3
export CUDA_LAUNCH_BLOCKING=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_CUDNN_V8_API_ENABLED=1
export CUDNN_BENCHMARK=1
export NVIDIA_TF32_OVERRIDE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

echo "=========================================="
echo "Training: AudioDepthFOA V3 (SH Order 7)"
echo "Input:  Binaural echoes (spectrogram)"
echo "Output: ERP depth (256x512) + SH7 coefficients (64)"
echo "        FOA guided: 4 (W, Y, Z, X)"
echo "        HOA learned: 60 (orders 2-7)"
echo "Log: $LOG_FILE"
echo "=========================================="

python3 utils/train_foa_v3.py \
    mode.mode=train \
    mode.experiment_name=audio_depth_foa_v3_echoes_erp_v1 \
    mode.batch_size=64 \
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
    model=audio_depth_foa_v3 \
    model.generator=unet_256 \
    model.proj_dim=128 \
    model.foa_dim=4 \
    model.sh_order=7 \
    model.scale_shift_hidden=256 \
    model.scale_shift_layers=4 \
    model.depth_weight=1.0 \
    model.foa_weight=0.1 \
    model.foa_use_cosine=True \
    model.foa_cosine_weight=0.1 \
    model.latent_reg_weight=0.0 \
    model.hist_weight=0.1 \
    model.foa_freeze_epochs=20 \
    "$@" 2>&1 | tee "$LOG_FILE"

echo "=========================================="
echo "Training complete!"
echo "Log saved to: $LOG_FILE"
echo "=========================================="
