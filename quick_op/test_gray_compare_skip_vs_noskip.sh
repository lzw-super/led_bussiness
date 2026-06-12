#!/bin/bash
# ============================================================
# 灰度对比可视化: SkipDenoiseNetNoPad vs NoSkipDenoiseNetNoPad
# ============================================================
# 单一变量对照: 两模型都在相同 Sony raw_gt + sensor10 ratio1-50
# 配置下训练, 唯一区别是是否带 concat skip connection。
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

# ---------- skip 模型 ----------
SKIP_MODEL=${SKIP_MODEL:-experiments/skip_nopad_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
SKIP_NET_OPT=${SKIP_NET_OPT:-options/base/network_g/skip_denoise_net_nopad_large.yaml}
SKIP_SAVE=${SKIP_SAVE:-results/raw10_gray_compare/t-skip_nopad_large_sensor10_ratio1-50}

# ---------- 无 skip 模型 ----------
NOSKIP_MODEL=${NOSKIP_MODEL:-experiments/noskip_nopad_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
NOSKIP_NET_OPT=${NOSKIP_NET_OPT:-options/base/network_g/no_skip_denoise_net_nopad_large.yaml}
NOSKIP_SAVE=${NOSKIP_SAVE:-results/raw10_gray_compare/t-noskip_nopad_large_sensor10_ratio1-50}

BIN_PATHS=(
    "${BIN_PATH_0:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_0000.bin}"
    "${BIN_PATH_1:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_1_noisy.bin}"
)

BLACK_LEVEL=${BLACK_LEVEL:-65}
WHITE_LEVEL=${WHITE_LEVEL:-1023}
HEIGHT=${HEIGHT:-720}
WIDTH=${WIDTH:-1280}
RATIO=${RATIO:-5}   # 默认 ratio=5 (与之前 retrain 测试一致)
DEVICE=${DEVICE:-cuda}
CFA=${CFA:-RGGB}
GAMMA=${GAMMA:-2.2}
RESIDUAL_SCALE=${RESIDUAL_SCALE:-10}
ROI_SIZE=${ROI_SIZE:-256}

echo "=============================================="
echo "Skip vs NoSkip 灰度对比"
echo "  skip_model     : $SKIP_MODEL"
echo "  noskip_model   : $NOSKIP_MODEL"
echo "  ratio          : $RATIO"
echo "=============================================="

run_one() {
    local MODEL=$1 NET_OPT=$2 SAVE_BASE=$3 TAG=$4 BIN=$5
    local NAME=$(basename "$BIN" .bin)
    local SAVE_PATH="$SAVE_BASE/$NAME"
    mkdir -p "$SAVE_PATH"
    $PYTHON scripts/inference_raw10_bin_gray_compare.py \
        -p "$MODEL" \
        -opt "$NET_OPT" \
        --bin_path "$BIN" \
        --save_path "$SAVE_PATH" \
        --black_level "$BLACK_LEVEL" \
        --white_level "$WHITE_LEVEL" \
        --height "$HEIGHT" \
        --width "$WIDTH" \
        --ratio "$RATIO" \
        --device "$DEVICE" \
        --cfa "$CFA" \
        --gamma "$GAMMA" \
        --residual_scale "$RESIDUAL_SCALE" \
        --roi_size "$ROI_SIZE" \
        --output_tag "${TAG}_r${RATIO}"
}

for BIN in "${BIN_PATHS[@]}"; do
    [ ! -f "$BIN" ] && echo "[WARN] skip $BIN" && continue
    echo ""
    echo "========== $BIN @ ratio=$RATIO =========="
    run_one "$SKIP_MODEL"   "$SKIP_NET_OPT"   "$SKIP_SAVE"   "skip"   "$BIN"
    run_one "$NOSKIP_MODEL" "$NOSKIP_NET_OPT" "$NOSKIP_SAVE" "noskip" "$BIN"
done

echo ""
echo "完成:"
echo "  skip:   $SKIP_SAVE"
echo "  noskip: $NOSKIP_SAVE"