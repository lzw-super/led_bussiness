#!/bin/bash
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python
SCRIPT=scripts/data_preparation/extract_bayer_rect_subimages_with_metadata.py

DATA_PATH=${DATA_PATH:-/home/shared_files/datasets/led/Sony/Sony/long}
SAVE_PATH=${SAVE_PATH:-/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_480x640_sensor10}
SUFFIX=${SUFFIX:-.ARW}
N_THREAD=${N_THREAD:-8}

CROP_HEIGHT=${CROP_HEIGHT:-480}
CROP_WIDTH=${CROP_WIDTH:-640}
STEP_HEIGHT=${STEP_HEIGHT:-360}
STEP_WIDTH=${STEP_WIDTH:-480}
BLACK_LEVEL=${BLACK_LEVEL:-65}
WHITE_LEVEL=${WHITE_LEVEL:-1023}

echo "=============================================="
echo "预处理 Sony long -> 10-bit sensor-like rectangular patches"
echo "输入目录: $DATA_PATH"
echo "输出目录: $SAVE_PATH"
echo "packed patch: ${CROP_HEIGHT}x${CROP_WIDTH}, step=${STEP_HEIGHT}x${STEP_WIDTH}"
echo "target BL/WL: $BLACK_LEVEL/$WHITE_LEVEL"
echo "=============================================="

$PYTHON "$SCRIPT" \
    --data-path "$DATA_PATH" \
    --save-path "$SAVE_PATH" \
    --suffix "$SUFFIX" \
    --n-thread "$N_THREAD" \
    --crop-height "$CROP_HEIGHT" \
    --crop-width "$CROP_WIDTH" \
    --step-height "$STEP_HEIGHT" \
    --step-width "$STEP_WIDTH" \
    --remap-to-target-levels \
    --target-black-level "$BLACK_LEVEL" \
    --target-white-level "$WHITE_LEVEL"

echo "预处理完成: $(find "$SAVE_PATH" -type f -name '*.npz' | wc -l) files"
