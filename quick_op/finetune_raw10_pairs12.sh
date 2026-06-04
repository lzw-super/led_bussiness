#!/bin/bash
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

CONFIG=options/LED/finetune/raw10_pairs12_noskip.yaml
PRETRAIN_MODEL=experiments/nopad_NoSkipDenoiseNetV2_Pretrain_16_40k_100-300_crop128/models/net_g_latest.pth
EXP_NAME=raw10_pairs12_NoSkipDenoiseNetV2_Finetune_bl65_wl1023
NUM_GPU=${NUM_GPU:-1}
NUM_WORKER=${NUM_WORKER:-2}

echo "=============================================="
echo "准备 RAW10 微调数据..."
echo "=============================================="
$PYTHON scripts/prepare_raw10_pairs12_finetune.py \
    --src-root /home/shared_files/datasets/led/fintune-dataset/pairs-12 \
    --out-root /home/shared_files/datasets/led/fintune-dataset/pairs-12_npz \
    --black-level 65 \
    --white-level 1023

echo "=============================================="
echo "开始 LED RAW10 微调..."
echo "配置文件: $CONFIG"
echo "预训练模型: $PRETRAIN_MODEL"
echo "实验名称: $EXP_NAME"
echo "num_gpu: $NUM_GPU"
echo "=============================================="

$PYTHON led/train.py \
    -opt $CONFIG \
    --force_yml name=$EXP_NAME \
    path:pretrain_network_g=$PRETRAIN_MODEL \
    num_gpu=$NUM_GPU \
    datasets:train:num_worker_per_gpu=$NUM_WORKER

EXP_NAME="$EXP_NAME" $PYTHON - <<'PY'
import os
from pathlib import Path
import torch

src = Path("experiments") / os.environ["EXP_NAME"] / "models" / "net_g_latest.pth"
dst = src.with_name("net_g_latest_deploy.pth")
ckpt = torch.load(src, map_location="cpu")
torch.save({"params": ckpt["params_deploy"]}, dst)
print(f"部署权重: {dst}")
PY

echo "微调完成！"
echo "模型路径: experiments/$EXP_NAME/models/"
