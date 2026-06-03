#!/bin/bash
# ============================================================
# 微调脚本 - LED两阶段微调
# ============================================================
# 功能：使用真实相机配对数据对预训练模型进行微调
# 输入：预训练模型权重 + 真实配对数据集 (短曝光/长曝光)
# 输出：微调后的模型权重 (可部署版本)
#
# 使用方法：
#   1. 准备配对数据集（短曝光噪声图 + 长曝光GT图）
#   2. 修改 CONFIG 和 PRETRAIN_MODEL
#   3. 运行: bash quick_op/finetune.sh
# ============================================================

# Python解释器路径
PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

# ============================================================
# 配置文件选择 (根据需要修改)
# ============================================================
# 可选配置：
#   - mydata.yaml          (自定义数据集)
#   - mydata_dws.yaml      (DWS卷积版本)
#   - mydata_official.yaml (官方配置)

CONFIG=options/LED/finetune/SID_SonyA7S2_CVPR20_ELD_Setting.yaml

# ============================================================
# 预训练模型路径 (根据需要修改)
# ============================================================
PRETRAIN_MODEL=experiments/nopad_NoSkipDenoiseNetV2_Pretrain_16_40k_100-300_crop128/models/net_g_latest.pth

# ============================================================
# 执行微调
# ============================================================
echo "=============================================="
echo "开始LED微调..."
echo "配置文件: $CONFIG"
echo "预训练模型: $PRETRAIN_MODEL"
echo "=============================================="

force_name="fintune_nopad_NoSkipDenoiseNetV2_16_40k_100-300_crop128"
# 获取配置文件中的实验名称
EXP_NAME=$(grep "^name:" $CONFIG | awk '{print $2}')
echo "实验名称: $EXP_NAME"
echo "实际名字: $force_name"

# 如果需要覆盖预训练模型路径，使用 --force_yml
$PYTHON led/train.py \
    -opt $CONFIG \
    --force_yml name=$force_name path:pretrain_network_g=$PRETRAIN_MODEL \

echo "微调完成！"
echo "模型路径: experiments/$EXP_NAME/models/"
echo ""
echo "微调阶段说明："
echo "  Stage 1 (align_iter): 相机特定参数对齐"
echo "  Stage 2 (oomn_iter):  最优相机匹配优化"
echo "  最终输出: params_deploy (可部署版本)"