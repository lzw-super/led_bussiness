#!/bin/bash
# ============================================================
# 灰度对比可视化 (大模型对照: 官方 LED CVPR20 RepNR-UNet 预训练)
# ============================================================
# 用途: 用 LED 官方放出的、参数量更大的 UNetArch + RepNR 预训练权重
#       (~7.76M deploy 参数, Ratio 100-300 训练) 对同一张 RAW10 跑去噪,
#       和小模型 (NoSkipDenoiseNetNoPad, 368K) 的结果做对比,
#       判断"效果不行"是模型容量不足,还是数据/任务设置的问题。
#
# 注意:
#   - 官方权重是在 Sony 14-bit 数据上训练的 (BL≈512, WL≈16383),
#     但模型内部输入是归一化到 [0,1] 的浮点,所以推理时按本地 sensor
#     的 BL=65/WL=1023 归一化即可 -- 这一步与小模型完全相同。
#   - 该权重在 ratio 100-300 训练,我们 sensor10 数据在低 ratio
#     (5-50) 测试时可能不是最优区间,需要扫一下 ratio。
# ============================================================
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

MODEL_PATH=${MODEL_PATH:-/home/shared_files/model_weights/led/LED_Pretrain_None_None_CVPR20_Setting_Ratio100-300.pth}
NETWORK_OPT=${NETWORK_OPT:-options/base/network_g/repnr_unet.yaml}
SAVE_ROOT=${SAVE_ROOT:-results/raw10_gray_compare/t-official_led_unet_ratio100-300}

BIN_PATHS=(
    "${BIN_PATH_0:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_0000.bin}"
    "${BIN_PATH_1:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_1_noisy.bin}"
)

BLACK_LEVEL=${BLACK_LEVEL:-65}
WHITE_LEVEL=${WHITE_LEVEL:-1023}
HEIGHT=${HEIGHT:-720}
WIDTH=${WIDTH:-1280}
DEVICE=${DEVICE:-cuda}
CFA=${CFA:-RGGB}
GAMMA=${GAMMA:-2.2}
RESIDUAL_SCALE=${RESIDUAL_SCALE:-10}
ROI_SIZE=${ROI_SIZE:-256}

# 默认扫多个 ratio: 模型在 100-300 训练, 小 ratio 可能不在域内
# 想只跑单个 ratio 时设置 RATIOS="5"
RATIOS=${RATIOS:-"5 50 100 200"}

echo "=============================================="
echo "RAW10 bin 大模型(官方 LED UNet)灰度对比可视化"
echo "  model        : $MODEL_PATH"
echo "  network_opt  : $NETWORK_OPT"
echo "  save_root    : $SAVE_ROOT"
echo "  RAW          : ${WIDTH}x${HEIGHT}, BL=$BLACK_LEVEL, WL=$WHITE_LEVEL"
echo "  CFA          : $CFA, gamma=$GAMMA"
echo "  ratios       : $RATIOS"
echo "  residual x   : $RESIDUAL_SCALE"
echo "  device       : $DEVICE"
echo "=============================================="

if [ ! -f "$MODEL_PATH" ]; then
    echo "[ERR] 模型权重不存在: $MODEL_PATH"
    exit 1
fi

for BIN_PATH in "${BIN_PATHS[@]}"; do
    NAME=$(basename "$BIN_PATH" .bin)
    if [ ! -f "$BIN_PATH" ]; then
        echo "[WARN] 跳过不存在的 bin: $BIN_PATH"
        continue
    fi
    for RATIO in $RATIOS; do
        SAVE_PATH="$SAVE_ROOT/$NAME"
        OUTPUT_TAG="official_unet_r${RATIO}"
        echo ""
        echo "---------- $NAME @ ratio=$RATIO ----------"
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
done

echo ""
echo "完成。输出目录: $SAVE_ROOT"
echo "对比小模型结果: results/raw10_gray_compare/t-noskip_nopad_large_sensor10_pairs12gt_retrain/"
