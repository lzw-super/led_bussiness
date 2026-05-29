#!/bin/bash
# ============================================================
# 数据预处理脚本 - RAW图像切分打包
# ============================================================
# 功能：将大尺寸RAW图像切分成多个小块(patches)，增加训练样本数量
# 输入：RAW图像文件（如 .ARW, .DNG, .NEF 等）
# 输出：npz格式的切块文件，包含图像数据和元数据
#
# 使用方法：
#   1. 修改 --data-path 为你的RAW图像目录
#   2. 修改 --save-path 为输出目录
#   3. 运行: bash quick_op/preprocess.sh
# ============================================================

# Python解释器路径
PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

# 脚本路径
SCRIPT=scripts/data_preparation/extract_bayer_subimages_with_metadata.py
SCRIPT2=scripts/data_preparation/bayer_to_npy.py
# ============================================================
# 参数配置 (根据需要修改)
# ============================================================
# 输入：RAW图像目录
DATA_PATH=/home/shared_files/datasets/led/Sony/Sony/long/
# 切块大小 (pack后的尺寸，原图的一半)
# 例如：crop-size=128 表示输出128x128的patch
CROP_SIZE=80

# 切块步长 (step < crop_size 产生重叠patch，增加样本数量)
# step=64 表示50%重叠，样本数量翻倍
# step=128 表示无重叠
STEP=512

# 输出：切分后的npz文件保存目录
SAVE_PATH=/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_${CROP_SIZE}_${STEP}

# RAW文件后缀
SUFFIX=.ARW


DATA_PATH_ROOT=/home/shared_files/datasets/led/Sony/Sony/
SAVE_PATH_npy=$DATA_PATH_ROOT/Sony_npy/
# 多线程数量
N_THREAD=8
echo "=============================================="
echo "开始数据预处理...（测试）"
echo "输入目录: $DATA_PATH_ROOT"
echo "输出目录: $SAVE_PATH_npy"
echo "=============================================="
$PYTHON $SCRIPT2 \
    --data-path $DATA_PATH_ROOT \
    --save-path $SAVE_PATH_npy \
    --suffix $SUFFIX \
    --n-thread $N_THREAD
# ============================================================
# 执行切分
# ============================================================
# echo "=============================================="
# echo "开始数据预处理...（训练）"
# echo "输入目录: $DATA_PATH"
# echo "输出目录: $SAVE_PATH"
# echo "切块大小: ${CROP_SIZE}x${CROP_SIZE}"
# echo "切块步长: $STEP"
# echo "=============================================="

# $PYTHON $SCRIPT \
#     --data-path $DATA_PATH \
#     --save-path $SAVE_PATH \
#     --suffix $SUFFIX \
#     --crop-size $CROP_SIZE \
#     --step $STEP \
#     --n-thread $N_THREAD

# echo "预处理完成！"
# echo "输出文件数量: $(find $SAVE_PATH -type f -name "*.npz" | wc -l)"
