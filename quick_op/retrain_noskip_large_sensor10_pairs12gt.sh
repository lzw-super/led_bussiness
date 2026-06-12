#!/bin/bash
# ============================================================
# 少数据再训练脚本 (Pairs-12 GT + 虚拟相机噪声)
# ============================================================
# 功能: 在 10-bit sensor 预训练权重基础上,使用实采的 6 张 clean(GT)
#       做小数据再训练。noisy 不用实采,而是由训练流程内的
#       VirtualNoisyPairGenerator(noise_g_virtual_sensor10) 在线生成,
#       与预训练完全一致。
#
# 流程:
#   1. 离线增强: 将 clean RAW10 bin 解包 + 切 patch + flip/180°
#      ~> 输出 ~144 个 240x320 packed npz(对应原图 480x640)
#   2. 再训练: 加载 pretrain 权重 -> 小 lr / 短 iter 微调
#   3. 导出 deploy.pth 与 ONNX
# ============================================================
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

CONFIG=${CONFIG:-options/LED/pretrain/NoSkipDenoiseNetNoPad_Large_Sensor10_Pairs12GT_Retrain.yaml}
EXP_NAME=${EXP_NAME:-noskip_nopad_large_sensor10_pairs12gt_retrain}

# 预训练权重(来自 sensor10 480x640 的 ratio1-50 预训练)
PRETRAIN_MODEL=${PRETRAIN_MODEL:-experiments/noskip_nopad_large_sensor10_ratio1-50_480x640/models/net_g_latest.pth}

# 数据相关
SRC_ROOT=${SRC_ROOT:-/home/shared_files/datasets/led/fintune-dataset/pairs-12}
DATAROOT=${DATAROOT:-/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/pairs12_gt_retrain_patches_480x640_sensor10}
VAL_DATAROOT=${VAL_DATAROOT:-/home/shared_files/datasets/led/Sony/Sony/Sony_npy}

NUM_GPU=${NUM_GPU:-1}
NUM_WORKER=${NUM_WORKER:-2}

# 与预训练保持一致(BL/WL/分辨率)
BLACK_LEVEL=${BLACK_LEVEL:-65}
WHITE_LEVEL=${WHITE_LEVEL:-1023}
RAW_W=${RAW_W:-1280}
RAW_H=${RAW_H:-720}

# packed 域裁剪 240x320 -> 对应原图 480x640
CROP_H=${CROP_H:-240}
CROP_W=${CROP_W:-320}
STEP_H=${STEP_H:-120}
STEP_W=${STEP_W:-160}

# 导出 ONNX 用的输入尺寸(packed 后,与 inference 对齐)
NETWORK_OPT=options/base/network_g/no_skip_denoise_net_nopad_large.yaml
ONNX_INPUT_H=${ONNX_INPUT_H:-360}
ONNX_INPUT_W=${ONNX_INPUT_W:-640}

echo "=============================================="
echo "Step 1/3: 离线增强 (clean RAW10 -> npz patches)"
echo "  src     : $SRC_ROOT"
echo "  out     : $DATAROOT"
echo "  packed crop=${CROP_H}x${CROP_W}, step=${STEP_H}x${STEP_W}"
echo "  BL/WL   : $BLACK_LEVEL / $WHITE_LEVEL"
echo "=============================================="
$PYTHON scripts/prepare_raw10_pairs12_gt_retrain.py \
    --src-root "$SRC_ROOT" \
    --out-root "$DATAROOT" \
    --width "$RAW_W" \
    --height "$RAW_H" \
    --black-level "$BLACK_LEVEL" \
    --white-level "$WHITE_LEVEL" \
    --crop-h-packed "$CROP_H" \
    --crop-w-packed "$CROP_W" \
    --step-h-packed "$STEP_H" \
    --step-w-packed "$STEP_W"

NUM_PATCH=$(find "$DATAROOT" -type f -name '*.npz' | wc -l)
echo "[OK] 生成 $NUM_PATCH 个 patch"

if [ "$NUM_PATCH" -eq 0 ]; then
    echo "[ERR] 没有生成任何训练 patch,中止"
    exit 1
fi

echo "=============================================="
echo "Step 2/3: 加载预训练权重 -> 再训练"
echo "  config       : $CONFIG"
echo "  exp_name     : $EXP_NAME"
echo "  pretrain     : $PRETRAIN_MODEL"
echo "  dataroot     : $DATAROOT"
echo "  val_dataroot : $VAL_DATAROOT"
echo "  num_gpu      : $NUM_GPU"
echo "=============================================="

if [ ! -f "$PRETRAIN_MODEL" ]; then
    echo "[ERR] 找不到预训练权重: $PRETRAIN_MODEL"
    exit 1
fi

$PYTHON led/train.py \
    -opt "$CONFIG" \
    --force_yml name="$EXP_NAME" \
    path:pretrain_network_g="$PRETRAIN_MODEL" \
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
echo "Step 3/3: 导出 deploy 权重与 ONNX"
echo "=============================================="
$PYTHON scripts/deploy_pth.py \
    -p "$TRAIN_PTH" \
    -opt "$NETWORK_OPT" \
    --output_path "$DEPLOY_PTH"

$PYTHON scripts/export_onnx.py \
    -p "$DEPLOY_PTH" \
    -opt "$NETWORK_OPT" \
    --skip_repnr \
    --input_height "$ONNX_INPUT_H" \
    --input_width "$ONNX_INPUT_W" \
    --output_path "$ONNX_PATH"

echo "=============================================="
echo "完成:"
echo "  train  : $TRAIN_PTH"
echo "  deploy : $DEPLOY_PTH"
echo "  onnx   : $ONNX_PATH"
echo "=============================================="
