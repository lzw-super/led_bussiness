#!/bin/bash
# Noise visualization - GT RGB vs Noisy RGB comparison

cd /home/lizhengwu/desktop/LED

DATA_PATH="/home/shared_files/datasets/led/Sony/Sony/short/"
NOISE_CONFIG="options/base/noise_g/noise_g_virtual_extreme_lowlight.yaml"
RATIO=100

/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python scripts/data_preparation/visualize_noise.py \
    --data_path $DATA_PATH \
    --noise_config $NOISE_CONFIG \
    --ratio $RATIO \
    --num_samples 5 \
    --save_path ./noise_vis/

echo "Done! Check ./noise_vis/"