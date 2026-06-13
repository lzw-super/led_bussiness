#!/bin/bash
# ============================================================
# 知识蒸馏: 带 skip 的官方 LED UNet (teacher) -> NoSkipDenoiseNetNoPad (student)
# ============================================================
# 教师: /home/shared_files/model_weights/led/LED_Pretrain_None_None_CVPR20_Setting_Ratio100-300.pth
# 学生: NoSkipDenoiseNetNoPad-Large (无 skip, 嵌入式友好)
# 损失: alpha * L1(student, GT) + beta * (L1 + Sobel + Laplacian + SSIM)(student, teacher)
# 数据: sensor10 数据集, ratio_range [100, 300] (匹配教师)
# ============================================================
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

CONFIG=${CONFIG:-options/LED/pretrain/Distill_NoSkip_From_LEDUNet_Sensor10_Ratio100-300.yaml}
EXP_NAME=${EXP_NAME:-distill_noskip_from_ledunet_sensor10_ratio100-300}
DATAROOT=${DATAROOT:-/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_480x640_sensor10}
VAL_DATAROOT=${VAL_DATAROOT:-/home/shared_files/datasets/led/Sony/Sony/Sony_npy}
NUM_GPU=${NUM_GPU:-1}
NUM_WORKER=${NUM_WORKER:-4}

NETWORK_OPT=options/base/network_g/no_skip_denoise_net_nopad_large.yaml
ONNX_INPUT_H=${ONNX_INPUT_H:-360}
ONNX_INPUT_W=${ONNX_INPUT_W:-640}

echo "=============================================="
echo "Distillation: LED UNet (teacher, with skip) -> NoSkipDenoiseNetNoPad (student)"
echo "  config   : $CONFIG"
echo "  exp_name : $EXP_NAME"
echo "  dataroot : $DATAROOT"
echo "  val_root : $VAL_DATAROOT"
echo "  num_gpu  : $NUM_GPU"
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
