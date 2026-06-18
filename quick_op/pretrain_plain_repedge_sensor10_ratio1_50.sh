#!/bin/bash
# ============================================================
# PlainRepEdgeDenoiseNet-Large sensor10 ratio1-50 pretrain
# ============================================================
# 排查实验: 验证 RepEdgeDownsample 在 ratio50 上崩盘是否由 downscale=2 引起.
#
# 与 RepEdgeDownsampleDenoiseNet 的区别:
#   - 移除 space_to_depth / depth_to_space 下采样,
#   - RepEdge 主干直接在 480x640 全分辨率上跑;
#   - 其他超参 (width=32, num_blocks=8, residual, use_edge, 训练 lr / iter /
#     batch / 验证集) 完全一致.
#
# 预期:
#   - 如果 ratio50 能在 5k-10k iter 恢复到 25+ dB, 说明 downscale=2 是元凶;
#   - 如果 ratio50 仍然 20 以下, 说明全局残差或 edge 分支也参与导致崩盘,
#     需要进一步做 ablation (residual=false 或 use_edge=false).
# ============================================================
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

CONFIG=${CONFIG:-options/LED/pretrain/PlainRepEdgeDenoiseNet_Large_Sensor10_Ratio1-50_480x640.yaml}
EXP_NAME=${EXP_NAME:-plain_repedge_large_sensor10_ratio1-50_480x640}
DATAROOT=${DATAROOT:-/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_480x640_sensor10}
VAL_DATAROOT=${VAL_DATAROOT:-/home/shared_files/datasets/led/Sony/Sony/Sony_npy}
NUM_GPU=${NUM_GPU:-1}
NUM_WORKER=${NUM_WORKER:-4}

NETWORK_OPT=options/base/network_g/plain_repedge_denoise_net.yaml
ONNX_INPUT_H=${ONNX_INPUT_H:-360}
ONNX_INPUT_W=${ONNX_INPUT_W:-640}

echo "=============================================="
echo "PlainRepEdgeDenoiseNet-Large sensor10 ratio1-50 pretrain"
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
echo "RepEdge -> deploy pth (融合 RepEdgeConv 多分支)"
echo "=============================================="
$PYTHON scripts/embedded_deploy_pth.py \
    -p "$TRAIN_PTH" \
    -opt "$NETWORK_OPT" \
    --output_path "$DEPLOY_PTH" \
    --input_height "$ONNX_INPUT_H" \
    --input_width "$ONNX_INPUT_W"

echo "=============================================="
echo "deploy pth -> ONNX"
echo "  临时生成 deploy=True 的网络配置以匹配 fused 权重."
echo "=============================================="
DEPLOY_NETWORK_OPT=experiments/$EXP_NAME/models/plain_repedge_denoise_net_deploy.yaml
$PYTHON - <<EOF
import os, yaml
src = yaml.safe_load(open("$NETWORK_OPT"))
src['network_g']['deploy'] = True
os.makedirs(os.path.dirname("$DEPLOY_NETWORK_OPT"), exist_ok=True)
yaml.safe_dump(src, open("$DEPLOY_NETWORK_OPT", 'w'), allow_unicode=True)
print(f"已生成 deploy=True 的网络配置: $DEPLOY_NETWORK_OPT")
EOF

$PYTHON scripts/export_onnx.py \
    -p "$DEPLOY_PTH" \
    -opt "$DEPLOY_NETWORK_OPT" \
    --skip_repnr \
    --input_height "$ONNX_INPUT_H" \
    --input_width "$ONNX_INPUT_W" \
    --output_path "$ONNX_PATH"

echo "完成:"
echo "  train:  $TRAIN_PTH"
echo "  deploy: $DEPLOY_PTH"
echo "  onnx:   $ONNX_PATH"
