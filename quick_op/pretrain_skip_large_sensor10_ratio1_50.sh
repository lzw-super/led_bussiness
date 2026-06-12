#!/bin/bash
# ============================================================
# SkipDenoiseNetNoPad-Large sensor10 ratio1-50 pretrain (对照实验)
# ============================================================
# 与 pretrain_noskip_large_sensor10_ratio1_50.sh 完全相同的训练配置
# (数据集, 噪声生成器, 优化器, 总 iter), 仅把网络换成 SkipDenoiseNetNoPad
# (加回 U-Net concat skip), 用于隔离 "skip connection 是否是 10-bit sensor
# 上效果不足的根因".
# ============================================================
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

CONFIG=${CONFIG:-options/LED/pretrain/SkipDenoiseNetNoPad_Large_Sensor10_Ratio1-50_480x640.yaml}
EXP_NAME=${EXP_NAME:-skip_nopad_large_sensor10_ratio1-50_480x640}
DATAROOT=${DATAROOT:-/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_480x640_sensor10}
VAL_DATAROOT=${VAL_DATAROOT:-/home/shared_files/datasets/led/Sony/Sony/Sony_npy}
NUM_GPU=${NUM_GPU:-1}
NUM_WORKER=${NUM_WORKER:-4}

NETWORK_OPT=options/base/network_g/skip_denoise_net_nopad_large.yaml
ONNX_INPUT_H=${ONNX_INPUT_H:-360}
ONNX_INPUT_W=${ONNX_INPUT_W:-640}

echo "=============================================="
echo "SkipDenoiseNetNoPad-Large sensor10 ratio1-50 pretrain (with skip)"
echo "配置: $CONFIG"
echo "实验名: $EXP_NAME"
echo "数据集: $DATAROOT"
echo "验证集: $VAL_DATAROOT"
echo "num_gpu: $NUM_GPU"
echo "=============================================="

$PYTHON led/train.py \
    -opt "$CONFIG" \
    --force_yml name="$EXP_NAME" \
    datasets:train:dataroot="$DATAROOT" \
    datasets:val_ratio1:dataroot="$VAL_DATAROOT" \
    datasets:val_ratio10:dataroot="$VAL_DATAROOT" \
    datasets:val_ratio50:dataroot="$VAL_DATAROOT" \
    datasets:train:num_worker_per_gpu="$NUM_WORKER" \
    num_gpu="$NUM_GPU"

TRAIN_PTH=experiments/$EXP_NAME/models/net_g_latest.pth
DEPLOY_PTH=experiments/$EXP_NAME/models/net_g_latest_deploy.pth
ONNX_PATH=experiments/$EXP_NAME/models/net_g_latest_deploy_${ONNX_INPUT_H}x${ONNX_INPUT_W}.onnx

echo "=============================================="
echo "RepNR -> deploy pth"
echo "=============================================="
$PYTHON scripts/deploy_pth.py \
    -p "$TRAIN_PTH" \
    -opt "$NETWORK_OPT" \
    --output_path "$DEPLOY_PTH"

echo "=============================================="
echo "deploy pth -> ONNX"
echo "=============================================="
$PYTHON scripts/export_onnx.py \
    -p "$DEPLOY_PTH" \
    -opt "$NETWORK_OPT" \
    --skip_repnr \
    --input_height "$ONNX_INPUT_H" \
    --input_width "$ONNX_INPUT_W" \
    --output_path "$ONNX_PATH"

echo "完成:"
echo "  train:  $TRAIN_PTH"
echo "  deploy: $DEPLOY_PTH"
echo "  onnx:   $ONNX_PATH"
