#!/bin/bash
# NoSkipDenoiseNetMono 单通道 Bayer mosaic 去噪预训练

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python
CONFIG=options/LED/pretrain/NoSkipDenoiseNetMono_Pretrain.yaml

echo "=============================================="
echo "NoSkipDenoiseNetMono 预训练"
echo "配置: $CONFIG"
echo "=============================================="

$PYTHON led/train.py -opt $CONFIG --auto_resume
