#!/bin/bash
# ============================================================
# .bin RAW 文件推理脚本
# ============================================================
# 功能：使用部署后的模型对 .bin 格式的 RAW 图像进行降噪推理
# 输入：.bin RAW 文件 (uint16, 1280x720, RGGB Bayer)
# 输出：降噪后的 RGB 图像 + 原图 + 对比图
# ============================================================

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

# ============================================================
# 参数配置
# ============================================================
# 模型权重路径（使用 deploy 后的纯净权重）
MODEL_PATH=/home/lizhengwu/desktop/LED/experiments/nopad_NoSkipDenoiseNetV2_Pretrain_16_40k_100-300_crop128/models/net_g_latest_deploy.pth

# 网络架构配置
NETWORK_OPT=/home/lizhengwu/desktop/LED/options/base/network_g/no_skip_denoise_net_v2.yaml

# 输入 bin 文件
BIN_PATH=/home/shared_files/datasets/led/test_raw/tdm_in_0000-sub.bin

# 输出目录
SAVE_PATH=./results/bin_inference_tdm/

# RAW 图像参数
BLACK_LEVEL=15
WHITE_LEVEL=255
HEIGHT=720
WIDTH=1280
BAYER_PATTERN=RGGB
DTYPE=uint8

# 推理参数
RATIO=10
BPS=8

# ============================================================
# 执行推理
# ============================================================
echo "=============================================="
echo ".bin RAW 图像降噪推理"
echo "  模型: $MODEL_PATH"
echo "  输入: $BIN_PATH"
echo "  输出: $SAVE_PATH"
echo "  RAW : ${HEIGHT}x${WIDTH}, BL=$BLACK_LEVEL, WL=$WHITE_LEVEL"
echo "=============================================="

$PYTHON scripts/inference_bin.py \
    -p $MODEL_PATH \
    -opt $NETWORK_OPT \
    --bin_path $BIN_PATH \
    --save_path $SAVE_PATH \
    --black_level $BLACK_LEVEL \
    --white_level $WHITE_LEVEL \
    --height $HEIGHT \
    --width $WIDTH \
    --bayer_pattern $BAYER_PATTERN \
    --dtype $DTYPE \
    --ratio $RATIO \
    --bps $BPS \
    --skip_repnr

echo "处理完成！输出目录: $SAVE_PATH"
