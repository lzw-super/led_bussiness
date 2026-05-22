#!/bin/bash
# ============================================================
# 预训练脚本 - 虚拟噪声训练
# ============================================================
# 功能：使用虚拟噪声生成器训练RAW图像去噪模型
# 输入：预处理后的npz数据集 + 虚拟噪声参数
# 输出：预训练模型权重文件
#
# 使用方法：
#   1. 修改 CONFIG 为你的配置文件路径
#   2. 运行: bash quick_op/pre_train.sh
# ============================================================

# Python解释器路径
PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

# ============================================================
# 配置文件选择 (根据需要修改)
# ============================================================
# 可选配置：
#   - Tiny_LED_Pretrain.yaml       (轻量化模型，200k参数)
#   - Tiny_LED_Pretrain_low.yaml   (极暗环境版本)
#   - Tiny_LED_Pretrain_mix.yaml   (Mix训练策略版本，输入8通道输出4通道)
#   - Tiny_LED_Distill_Pretrain.yaml (知识蒸馏版本)
#   - CVPR20_ELD_Setting.yaml      (标准模型，30M参数)

# CONFIG=options/LED/pretrain/Tiny_LED_Pretrain.yaml
# CONFIG=options/LED/pretrain/Tiny_LED_Pretrain_mix.yaml
# options/LED/pretrain/TinyDenoiseNet_Pretrain.yaml
# options/LED/pretrain/CVPR20_ELD_Setting.yaml
# options/LED/pretrain/NoSkipDenoiseNetV2_Pretrain.yaml
CONFIG=options/LED/pretrain/NoSkipDenoiseNetV2_Pretrain.yaml
# ============================================================
# 可选参数
# ============================================================
# 自动恢复训练（从最新checkpoint继续）


# 覆盖配置参数（可选）
# FORCE_YML="--force_yml train:total_iter=10000"

# ============================================================
# 执行预训练
# ============================================================
echo "=============================================="
echo "开始预训练..."
echo "配置文件: $CONFIG"
echo "=============================================="
# force_name="low_Tiny_LED_Pretrain_16_200k_100-300_crop128_192"
# force_dataroot="/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_128_192"
force_name="t_NoSkipDenoiseNetV2_Pretrain_16_40k_100-300_crop128"
force_dataroot="/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_128_512"

# force_name="mix_norepnr_Tiny_LED_Pretrain_30k_100-300_crop80_512"
# force_dataroot="/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_80_512"
# force_train_iter=10000  # train:total_iter=$force_train_iter
# 获取配置文件中的实验名称
EXP_NAME=$(grep "^name:" $CONFIG | awk '{print $2}')
echo "配置实验名称: $EXP_NAME"
echo "实际实验名称: $force_name"
echo "数据集路径: $force_dataroot"
echo "模型将保存至: experiments/$force_name/"

$PYTHON led/train.py \
    -opt $CONFIG \
    --force_yml name=$force_name datasets:train:dataroot=$force_dataroot


echo "预训练完成！"
echo "模型路径: experiments/$force_name/models/"