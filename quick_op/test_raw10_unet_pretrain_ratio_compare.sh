#!/bin/bash
set -e

# ============================================================
# RAW10 bin 官方UNet预训练模型 ratio 范围对比
# ============================================================
# 功能：同一张 MIPI RAW10 packed bin，分别使用
#   1) LED_Pretrain...Ratio1-200
#   2) LED_Pretrain...Ratio100-300
# 推理，并生成单独输出图 + 三栏对比图。
#
# 可覆盖参数示例：
#   RATIO=10 DEVICE=cuda bash quick_op/test_raw10_unet_pretrain_ratio_compare.sh
# ============================================================

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

MODEL_RATIO_1_200=${MODEL_RATIO_1_200:-/home/shared_files/model_weights/led/LED_Pretrain_None_None_CVPR20_Setting_Ratio1-200.pth}
MODEL_RATIO_100_300=${MODEL_RATIO_100_300:-/home/shared_files/model_weights/led/LED_Pretrain_None_None_CVPR20_Setting_Ratio100-300.pth}
NETWORK_OPT=${NETWORK_OPT:-options/base/network_g/repnr_unet.yaml}
BIN_PATH=${BIN_PATH:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_0000.bin}
SAVE_PATH=${SAVE_PATH:-results/raw10_bin_validation/tdm_in_raw10_0000_unet_pretrain_ratio_compare}

BLACK_LEVEL=${BLACK_LEVEL:-65}
WHITE_LEVEL=${WHITE_LEVEL:-1023}
HEIGHT=${HEIGHT:-720}
WIDTH=${WIDTH:-1280}
RATIO=${RATIO:-5}
BPS=${BPS:-8}
DEVICE=${DEVICE:-cuda}

echo "=============================================="
echo "RAW10 bin UNet预训练 ratio 范围对比"
echo "Ratio1-200 模型: $MODEL_RATIO_1_200"
echo "Ratio100-300模型: $MODEL_RATIO_100_300"
echo "网络: $NETWORK_OPT"
echo "输入: $BIN_PATH"
echo "输出: $SAVE_PATH"
echo "RAW : ${WIDTH}x${HEIGHT}, BL=$BLACK_LEVEL, WL=$WHITE_LEVEL, ratio=${RATIO}x, device=$DEVICE"
echo "=============================================="

echo ""
echo "---------- Ratio1-200 ----------"
$PYTHON scripts/inference_raw10_bin.py \
    -p "$MODEL_RATIO_1_200" \
    -opt "$NETWORK_OPT" \
    --bin_path "$BIN_PATH" \
    --save_path "$SAVE_PATH" \
    --black_level "$BLACK_LEVEL" \
    --white_level "$WHITE_LEVEL" \
    --height "$HEIGHT" \
    --width "$WIDTH" \
    --ratio "$RATIO" \
    --bps "$BPS" \
    --output_tag ratio1_200 \
    --save_preprocessed \
    --device "$DEVICE"

echo ""
echo "---------- Ratio100-300 ----------"
$PYTHON scripts/inference_raw10_bin.py \
    -p "$MODEL_RATIO_100_300" \
    -opt "$NETWORK_OPT" \
    --bin_path "$BIN_PATH" \
    --save_path "$SAVE_PATH" \
    --black_level "$BLACK_LEVEL" \
    --white_level "$WHITE_LEVEL" \
    --height "$HEIGHT" \
    --width "$WIDTH" \
    --ratio "$RATIO" \
    --bps "$BPS" \
    --output_tag ratio100_300 \
    --device "$DEVICE"

SAVE_PATH="$SAVE_PATH" BIN_PATH="$BIN_PATH" RATIO="$RATIO" BLACK_LEVEL="$BLACK_LEVEL" WHITE_LEVEL="$WHITE_LEVEL" $PYTHON - <<'PY'
import os
from pathlib import Path

import cv2
import numpy as np

save_path = Path(os.environ["SAVE_PATH"])
base_name = Path(os.environ["BIN_PATH"]).stem
ratio = os.environ["RATIO"]
black_level = os.environ["BLACK_LEVEL"]
white_level = os.environ["WHITE_LEVEL"]

paths = [
    save_path / f"{base_name}_ratio1_200_original.png",
    save_path / f"{base_name}_ratio1_200_denoised.png",
    save_path / f"{base_name}_ratio100_300_denoised.png",
]
labels = ["Original", "Denoised Ratio1-200", "Denoised Ratio100-300"]

imgs = []
for path in paths:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    imgs.append(img)

h, w = imgs[0].shape[:2]
imgs = [cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) for img in imgs]

font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = max(0.6, w / 900)
thickness = max(1, int(font_scale * 1.5))
title_h = int(44 * font_scale)
label_h = int(38 * font_scale)
bar_h = title_h + label_h
bar = np.full((bar_h, w * len(imgs), 3), 40, dtype=np.uint8)

title = f"{base_name} | BL={black_level} WL={white_level} Ratio={ratio}x"
(tw, _), _ = cv2.getTextSize(title, font, font_scale * 0.8, thickness)
cv2.putText(
    bar,
    title,
    ((bar.shape[1] - tw) // 2, title_h - int(10 * font_scale)),
    font,
    font_scale * 0.8,
    (215, 215, 215),
    thickness,
    cv2.LINE_AA,
)

colors = [(0, 200, 255), (0, 255, 0), (120, 220, 255)]
for idx, (label, color) in enumerate(zip(labels, colors)):
    (lw, _), _ = cv2.getTextSize(label, font, font_scale, thickness)
    x0 = idx * w
    cv2.putText(
        bar,
        label,
        (x0 + (w - lw) // 2, title_h + label_h - int(8 * font_scale)),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )

comparison = np.vstack([bar, np.hstack(imgs)])
for idx in range(1, len(imgs)):
    cv2.line(comparison, (idx * w, 0), (idx * w, bar_h + h), (255, 255, 255), 2)

out_path = save_path / f"{base_name}_ratio1_200_vs_ratio100_300_comparison.png"
cv2.imwrite(str(out_path), comparison)
print(f"三栏对比图: {out_path}")
PY

echo "对比完成！输出目录: $SAVE_PATH"
