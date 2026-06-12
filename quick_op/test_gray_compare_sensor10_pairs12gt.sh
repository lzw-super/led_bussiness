#!/bin/bash
# ============================================================
# 灰度对比可视化脚本
# ============================================================
# 用法:
#   bash quick_op/test_gray_compare_sensor10_pairs12gt.sh
#
# 默认使用 pairs12-GT 再训练得到的权重, 对两张测试 bin 各跑一次,
# 产出 4 类灰度对比图(channel-mean / full-res demosaic / per-channel / center ROI)。
# ============================================================
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

MODEL_PATH=${MODEL_PATH:-experiments/noskip_nopad_large_sensor10_pairs12gt_retrain/models/net_g_latest_deploy.pth}
NETWORK_OPT=${NETWORK_OPT:-options/base/network_g/no_skip_denoise_net_nopad_large.yaml}
SAVE_ROOT=${SAVE_ROOT:-results/raw10_gray_compare/t-noskip_nopad_large_sensor10_pairs12gt_retrain}

BIN_PATHS=(
    "${BIN_PATH_0:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_0000.bin}"
    "${BIN_PATH_1:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_1_noisy.bin}"
)

BLACK_LEVEL=${BLACK_LEVEL:-65}
WHITE_LEVEL=${WHITE_LEVEL:-1023}
HEIGHT=${HEIGHT:-720}
WIDTH=${WIDTH:-1280}
RATIO=${RATIO:-5}
DEVICE=${DEVICE:-cuda}
CFA=${CFA:-RGGB}
GAMMA=${GAMMA:-2.2}
RESIDUAL_SCALE=${RESIDUAL_SCALE:-10}
ROI_SIZE=${ROI_SIZE:-256}
OUTPUT_TAG=${OUTPUT_TAG:-pairs12gt_r${RATIO}}

echo "=============================================="
echo "RAW10 bin 模型去噪 - 灰度对比可视化"
echo "  model        : $MODEL_PATH"
echo "  network_opt  : $NETWORK_OPT"
echo "  save_root    : $SAVE_ROOT"
echo "  RAW          : ${WIDTH}x${HEIGHT}, BL=$BLACK_LEVEL, WL=$WHITE_LEVEL, ratio=${RATIO}x"
echo "  CFA          : $CFA, gamma=$GAMMA"
echo "  residual x   : $RESIDUAL_SCALE"
echo "  ROI size     : $ROI_SIZE"
echo "  device       : $DEVICE"
echo "  tag          : $OUTPUT_TAG"
echo "=============================================="

if [ ! -f "$MODEL_PATH" ]; then
    echo "[ERR] 模型权重不存在: $MODEL_PATH"
    exit 1
fi

for BIN_PATH in "${BIN_PATHS[@]}"; do
    NAME=$(basename "$BIN_PATH" .bin)
    SAVE_PATH="$SAVE_ROOT/$NAME"
    echo ""
    echo "---------- $NAME ----------"
    if [ ! -f "$BIN_PATH" ]; then
        echo "[WARN] 跳过不存在的 bin: $BIN_PATH"
        continue
    fi
    $PYTHON scripts/inference_raw10_bin_gray_compare.py \
        -p "$MODEL_PATH" \
        -opt "$NETWORK_OPT" \
        --bin_path "$BIN_PATH" \
        --save_path "$SAVE_PATH" \
        --black_level "$BLACK_LEVEL" \
        --white_level "$WHITE_LEVEL" \
        --height "$HEIGHT" \
        --width "$WIDTH" \
        --ratio "$RATIO" \
        --device "$DEVICE" \
        --cfa "$CFA" \
        --gamma "$GAMMA" \
        --residual_scale "$RESIDUAL_SCALE" \
        --roi_size "$ROI_SIZE" \
        --output_tag "$OUTPUT_TAG"
done

echo ""
echo "完成。输出目录: $SAVE_ROOT"
