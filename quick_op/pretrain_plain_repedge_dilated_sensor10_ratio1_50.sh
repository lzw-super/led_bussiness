#!/bin/bash
# ============================================================
# PlainRepEdgeDenoiseNet + dilations=[1,2,4] sensor10 ratio1-50 pretrain
# ============================================================
# 排查实验: PlainRepEdge 在 ratio50 上 PSNR 已追平 skip, 但 SSIM 仅 0.51
# (noskip 0.73 / skip 0.67), 怀疑 17x17 感受野不足以恢复结构细节.
#
# 本实验在 PlainRepEdge 基础上加 dilations=[1,2,4] cycle, 等效感受野
# 从 17 扩到 ~35, 旨在:
#   - 进一步提升 ratio50 PSNR;
#   - 修复 SSIM 偏低问题 (目标 ratio50 SSIM >= 0.7);
#   - 不增加参数量, 不影响 NPU 部署 (dilated Conv2d 在算子白名单内).
#
# 与 plain_repedge / noskip / skip 三个对照实验共享训练超参, 可直接对比.
# ============================================================
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

CONFIG=${CONFIG:-options/LED/pretrain/PlainRepEdgeDilatedDenoiseNet_Large_Sensor10_Ratio1-50_480x640.yaml}
EXP_NAME=${EXP_NAME:-plain_repedge_dilated_large_sensor10_ratio1-50_480x640}
DATAROOT=${DATAROOT:-/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_480x640_sensor10}
VAL_DATAROOT=${VAL_DATAROOT:-/home/shared_files/datasets/led/Sony/Sony/Sony_npy}
NUM_GPU=${NUM_GPU:-1}
NUM_WORKER=${NUM_WORKER:-4}

NETWORK_OPT=options/base/network_g/plain_repedge_dilated_denoise_net.yaml
ONNX_INPUT_H=${ONNX_INPUT_H:-360}
ONNX_INPUT_W=${ONNX_INPUT_W:-640}

echo "=============================================="
echo "PlainRepEdgeDenoiseNet + dilations=[1,2,4] sensor10 ratio1-50 pretrain"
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
echo "RepEdge -> deploy pth (融合 RepEdgeConv 多分支, 含 dilated 卷积)"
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
DEPLOY_NETWORK_OPT=experiments/$EXP_NAME/models/plain_repedge_dilated_denoise_net_deploy.yaml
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
