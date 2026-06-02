#!/bin/bash
# ============================================================
# 测试/推理脚本 - RAW图像降噪处理
# ============================================================
# 功能：使用训练好的模型对RAW图像进行降噪处理，输出RGB图像
# 输入：训练好的模型权重 + RAW图像
# 输出：降噪后的RGB图像 + 可选对比图
#
# 使用方法：
#   1. 修改 MODEL_PATH 为你的模型路径
#   2. 修改 DATA_PATH 为待处理的RAW图像目录
#   3. 修改 SAVE_PATH 为输出目录
#   4. 运行: bash quick_op/test.sh
# ============================================================

# Python解释器路径
PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

# ============================================================
# 参数配置 (根据需要修改)
# ============================================================
# 模型权重路径
MODEL_PATH=/home/lizhengwu/desktop/LED/experiments/lite_norepnr_Tiny_LED_Pretrain_16_200k_100-300_crop128_512/models/net_g_38000.pth
MODEL_PATH=/home/lizhengwu/desktop/LED/experiments/nopad_NoSkipDenoiseNetV2_Pretrain_16_40k_100-300_crop128/models/net_g_latest.pth
# 待处理的RAW图像目录
DATA_PATH=/home/shared_files/datasets/led/test_raw/mydata/

# 输出目录
SAVE_PATH=./results/norepnr_mydata_vary_crop128/
SAVE_PATH=./results/gt-noskip_mydata_vary_crop128/
# 网络架构配置（与训练时保持一致）
# 可选：repnr_unet.yaml, unet.yaml, nafnet.yaml, restormer.yaml
NETWORK_OPT=options/base/network_g/repnr_unet_tiny_16.yaml
NETWORK_OPT=/home/lizhengwu/desktop/LED/options/base/network_g/no_skip_denoise_net_v2.yaml
# 数字增益倍数（提亮图像）
# 值越大图像越亮，但噪声也越明显
# 建议范围：50-300
RATIO=1

# 输出位深度（8或16）
BPS=16

# ============================================================
# 可选标志
# ============================================================
# --led        使用LED微调模型时启用
# --finetune   使用微调模型时启用
# --save_original      保存未降噪的原始图像
# --save_comparison    保存对比可视化图

FLAGS="--led --save_original --save_comparison"

# ============================================================
# 执行推理
# ============================================================
echo "=============================================="
echo "开始RAW图像降噪处理..."
echo "模型路径: $MODEL_PATH"
echo "输入目录: $DATA_PATH"
echo "输出目录: $SAVE_PATH"
echo "增益倍数: $RATIO"
echo "=============================================="

$PYTHON scripts/image_process_sub.py \
    -p $MODEL_PATH \
    --data_path $DATA_PATH \
    --save_path $SAVE_PATH \
    -opt $NETWORK_OPT \
    --ratio $RATIO \
    --bps $BPS \
    $FLAGS

echo "处理完成！"
echo "输出文件: $SAVE_PATH"