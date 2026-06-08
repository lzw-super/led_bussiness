#!/bin/bash
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

MODEL_PATH=${MODEL_PATH:-experiments/noskip_nopad_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
NETWORK_OPT=${NETWORK_OPT:-options/base/network_g/no_skip_denoise_net_nopad_large.yaml}
SAVE_ROOT=${SAVE_ROOT:-results/raw10_bin_validation/t-noskip_nopad_large_sensor10_ratio1-50_480x640}

BIN_PATHS=(
    "${BIN_PATH_0:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_0000.bin}"
    "${BIN_PATH_1:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_1_noisy.bin}"
)

BLACK_LEVEL=${BLACK_LEVEL:-65}
WHITE_LEVEL=${WHITE_LEVEL:-1023}
HEIGHT=${HEIGHT:-720}
WIDTH=${WIDTH:-1280}
RATIO=${RATIO:-5}
BPS=${BPS:-8}
DEVICE=${DEVICE:-cuda}
WB_VIS=${WB_VIS:-grayworld}
WB_REFERENCE=${WB_REFERENCE:-original}
MANUAL_WB_GAINS=${MANUAL_WB_GAINS:-}
CFA=${CFA:-RGGB}
GAMMA=${GAMMA:-2.2}
STATIC_WB_GAINS=${STATIC_WB_GAINS:-}

echo "=============================================="
echo "NoSkipDenoiseNetNoPad-Large sensor10 RAW10 bin test"
echo "模型: $MODEL_PATH"
echo "网络: $NETWORK_OPT"
echo "输出: $SAVE_ROOT"
echo "RAW : ${WIDTH}x${HEIGHT}, BL=$BLACK_LEVEL, WL=$WHITE_LEVEL, ratio=${RATIO}x"
echo "渲染: CFA=$CFA, gamma=$GAMMA, static_wb=$STATIC_WB_GAINS"
echo "设备: $DEVICE"
echo "WB可视化: $WB_VIS, reference=$WB_REFERENCE"
echo "=============================================="

EXTRA_ARGS=(--wb_vis "$WB_VIS" --wb_reference "$WB_REFERENCE" --cfa "$CFA" --gamma "$GAMMA")
if [ -n "$MANUAL_WB_GAINS" ]; then
    EXTRA_ARGS+=(--manual_wb_gains "$MANUAL_WB_GAINS")
fi
if [ -n "$STATIC_WB_GAINS" ]; then
    EXTRA_ARGS+=(--static_wb_gains "$STATIC_WB_GAINS")
fi

for BIN_PATH in "${BIN_PATHS[@]}"; do
    NAME=$(basename "$BIN_PATH" .bin)
    SAVE_PATH="$SAVE_ROOT/$NAME"
    echo ""
    echo "---------- $NAME ----------"
    $PYTHON scripts/inference_raw10_bin.py \
        -p "$MODEL_PATH" \
        -opt "$NETWORK_OPT" \
        --bin_path "$BIN_PATH" \
        --save_path "$SAVE_PATH" \
        --black_level "$BLACK_LEVEL" \
        --white_level "$WHITE_LEVEL" \
        --height "$HEIGHT" \
        --width "$WIDTH" \
        --ratio "$RATIO" \
        --bps "$BPS" \
        --device "$DEVICE" \
        --output_tag "noskip_nopad_large_sensor10_r${RATIO}" \
        "${EXTRA_ARGS[@]}" \
        --save_preprocessed
done

echo ""
echo "完成。输出目录: $SAVE_ROOT"
