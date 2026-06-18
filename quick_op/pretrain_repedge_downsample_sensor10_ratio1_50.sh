#!/bin/bash
# ============================================================
# RepEdgeDownsampleDenoiseNet-Large sensor10 ratio1-50 pretrain
# ============================================================
# 嵌入式部署首选结构:
#   - space_to_depth 把 RAW 4 通道特征搬到低分辨率 (240x320),
#     主干只在低分辨率上计算, SRAM 占用低;
#   - RepEdgeConv 训练时含 3x3 / 1x1 / identity / Sobel-Laplacian 边缘分支,
#     推理时通过 switch_to_deploy() 融合为单个 3x3 Conv2d;
#   - 不走 RepNR 系统, 部署权重通过 scripts/embedded_deploy_pth.py 生成.
#
# 训练超参与 pretrain_noskip_large_sensor10_ratio1_50.sh 保持一致,
# 仅替换网络结构, 方便与无 skip 大模型直接对比.
# ============================================================
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

CONFIG=${CONFIG:-options/LED/pretrain/RepEdgeDownsampleDenoiseNet_Large_Sensor10_Ratio1-50_480x640.yaml}
EXP_NAME=${EXP_NAME:-repedge_downsample_large_sensor10_ratio1-50_480x640}
DATAROOT=${DATAROOT:-/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_480x640_sensor10}
VAL_DATAROOT=${VAL_DATAROOT:-/home/shared_files/datasets/led/Sony/Sony/Sony_npy}
NUM_GPU=${NUM_GPU:-1}
NUM_WORKER=${NUM_WORKER:-4}

NETWORK_OPT=options/base/network_g/repedge_downsample_denoise_net.yaml
ONNX_INPUT_H=${ONNX_INPUT_H:-360}
ONNX_INPUT_W=${ONNX_INPUT_W:-640}

echo "=============================================="
echo "RepEdgeDownsampleDenoiseNet-Large sensor10 ratio1-50 pretrain"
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
echo "  注意: export_onnx.py 直接用 deploy=False 的 yaml 构建 fused 网络会 mismatch,"
echo "        需要临时把 network_g:deploy 改成 True. 这里通过 -opt 指向 deploy yaml."
echo "=============================================="
DEPLOY_NETWORK_OPT=experiments/$EXP_NAME/models/repedge_downsample_denoise_net_deploy.yaml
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
