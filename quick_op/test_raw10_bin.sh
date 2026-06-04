#!/bin/bash
set -e

# ============================================================
# RAW10 bin 验证脚本
# ============================================================
# 功能：MIPI RAW10 packed bin -> RAW10解包 -> RGGB 4通道预处理 -> 模型推理
# 输出：预处理npz + 原图/降噪图/对比图
#
# 可覆盖参数示例：
#   RATIO=10 FINETUNED_MODEL_PATH=... PRETRAINED_MODEL_PATH=... bash quick_op/test_raw10_bin.sh
# ============================================================

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

FINETUNED_MODEL_PATH=${FINETUNED_MODEL_PATH:-${MODEL_PATH:-experiments/raw10_pairs12_NoSkipDenoiseNetV2_Finetune_bl65_wl1023/models/net_g_latest_deploy.pth}}
PRETRAINED_MODEL_PATH=${PRETRAINED_MODEL_PATH:-experiments/nopad_NoSkipDenoiseNetV2_Pretrain_16_40k_100-300_crop128/models/net_g_latest_deploy.pth}
NETWORK_OPT=${NETWORK_OPT:-options/base/network_g/no_skip_denoise_net_v2.yaml}
BIN_PATH=${BIN_PATH:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_1_noisy.bin}
SAVE_PATH=${SAVE_PATH:-results/raw10_bin_validation/tdm_in_raw10_1_noisy}

BLACK_LEVEL=${BLACK_LEVEL:-65}
WHITE_LEVEL=${WHITE_LEVEL:-1023}
HEIGHT=${HEIGHT:-720}
WIDTH=${WIDTH:-1280}
RATIO=${RATIO:-5}
BPS=${BPS:-8}

echo "=============================================="
echo "RAW10 bin 模型验证"
echo "微调模型: $FINETUNED_MODEL_PATH"
echo "未微调模型: $PRETRAINED_MODEL_PATH"
echo "网络: $NETWORK_OPT"
echo "输入: $BIN_PATH"
echo "输出: $SAVE_PATH"
echo "RAW : ${WIDTH}x${HEIGHT}, BL=$BLACK_LEVEL, WL=$WHITE_LEVEL, ratio=${RATIO}x"
echo "=============================================="

echo ""
echo "---------- 微调模型 finetuned ----------"
$PYTHON scripts/inference_raw10_bin.py \
    -p "$FINETUNED_MODEL_PATH" \
    -opt "$NETWORK_OPT" \
    --bin_path "$BIN_PATH" \
    --save_path "$SAVE_PATH" \
    --black_level "$BLACK_LEVEL" \
    --white_level "$WHITE_LEVEL" \
    --height "$HEIGHT" \
    --width "$WIDTH" \
    --ratio "$RATIO" \
    --bps "$BPS" \
    --output_tag finetuned \
    --save_preprocessed

echo ""
echo "---------- 未微调模型 pretrained ----------"
$PYTHON scripts/inference_raw10_bin.py \
    -p "$PRETRAINED_MODEL_PATH" \
    -opt "$NETWORK_OPT" \
    --bin_path "$BIN_PATH" \
    --save_path "$SAVE_PATH" \
    --black_level "$BLACK_LEVEL" \
    --white_level "$WHITE_LEVEL" \
    --height "$HEIGHT" \
    --width "$WIDTH" \
    --ratio "$RATIO" \
    --bps "$BPS" \
    --output_tag pretrained

echo "验证完成！输出目录: $SAVE_PATH"
