#!/bin/bash
# ============================================================
# 单通道 Bayer mosaic 数据预处理脚本
# ============================================================
# 功能：将 RAW 图像处理为 1 通道 mosaic 训练数据
# - 全图保存（用于验证）
# - 滑窗切 patch（用于训练）
# 输出：npz 格式，键 im=[1,H,W] uint16，外加 raw_pattern 等元数据
# ============================================================

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python
SCRIPT_FULL=scripts/data_preparation/bayer_mono_to_npy.py
SCRIPT_EXTRACT=scripts/data_preparation/extract_bayer_mono_subimages.py

DATA_PATH_ROOT=/home/shared_files/datasets/led/Sony/Sony/
DATA_PATH_LONG=/home/shared_files/datasets/led/Sony/Sony/long/
CROP_SIZE=512
STEP=512
SUFFIX=.ARW
N_THREAD=8

# 训练集 GT 列表（防止验证场景泄漏到训练 patch）
TRAIN_PAIR_LIST=/home/lizhengwu/desktop/LED/datasets/txtfiles/SID/SonyA7S2/train.txt

SAVE_FULL=/home/shared_files/datasets/led/Sony/Sony_npy_mono/
SAVE_PATCHES=/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_mono_${CROP_SIZE}_${STEP}

echo "=============================================="
echo "开始数据预处理...（全图 - 验证集）"
echo "输入目录: $DATA_PATH_ROOT"
echo "输出目录: $SAVE_FULL"
echo "=============================================="
$PYTHON $SCRIPT_FULL \
    --data-path $DATA_PATH_ROOT \
    --save-path $SAVE_FULL \
    --suffix $SUFFIX \
    --n-thread $N_THREAD

echo "=============================================="
echo "开始数据预处理...（训练 patches，按 train.txt 过滤）"
echo "输入目录: $DATA_PATH_LONG"
echo "输出目录: $SAVE_PATCHES"
echo "切块大小: ${CROP_SIZE}x${CROP_SIZE}"
echo "切块步长: $STEP"
echo "过滤列表: $TRAIN_PAIR_LIST"
echo "=============================================="
$PYTHON $SCRIPT_EXTRACT \
    --data-path $DATA_PATH_LONG \
    --save-path $SAVE_PATCHES \
    --suffix $SUFFIX \
    --crop-size $CROP_SIZE \
    --step $STEP \
    --n-thread $N_THREAD \
    --pair-list $TRAIN_PAIR_LIST

echo "预处理完成！"
echo "训练 patches 数量: $(find $SAVE_PATCHES -type f -name '*.npz' | wc -l)"
