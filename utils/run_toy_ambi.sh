#!/bin/bash
# Train toy ambisonic SH coefficient estimator
# Usage: bash run_toy_ambi.sh  (or source from the utils/ directory)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python toy_ambi_estimation.py \
    --dataset_dir /root/storage/matterport3d_0303renew \
    --out_dir ./toy_ambi_out \
    --epochs 30 \
    --batch_size 16 \
    --lr 1e-3 \
    --stride 4 \
    --spec_size 256 512 \
    --base_ch 32 \
    --num_workers 4
