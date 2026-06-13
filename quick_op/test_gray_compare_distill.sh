#!/bin/bash
# ============================================================
# 蒸馏效果对比可视化:
#   - distill no-skip student (本次蒸馏训练产物)
#   - plain  no-skip baseline (无蒸馏, sensor10 ratio1-50 训练)
#   - skip   no-skip baseline (带 skip 对照, sensor10 ratio1-50 训练)
#
# 三个模型对同一组 RAW10 .bin 推理, 输出灰度对比图,
# 直观看蒸馏后 no-skip 学生是否拉到了 skip 教师的细节水平.
# ============================================================
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

# ---------- 蒸馏 no-skip student ----------
DISTILL_MODEL=${DISTILL_MODEL:-experiments/distill_noskip_from_ledunet_sensor10_ratio100-300/models/net_g_latest_deploy.pth}
DISTILL_NET_OPT=${DISTILL_NET_OPT:-options/base/network_g/no_skip_denoise_net_nopad_large.yaml}
DISTILL_SAVE=${DISTILL_SAVE:-results/raw10_distill_compare/distill_noskip}

# ---------- plain no-skip baseline ----------
NOSKIP_MODEL=${NOSKIP_MODEL:-experiments/noskip_nopad_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
NOSKIP_NET_OPT=${NOSKIP_NET_OPT:-options/base/network_g/no_skip_denoise_net_nopad_large.yaml}
NOSKIP_SAVE=${NOSKIP_SAVE:-results/raw10_distill_compare/plain_noskip}

# ---------- skip baseline (有 skip 对照) ----------
SKIP_MODEL=${SKIP_MODEL:-experiments/skip_nopad_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
SKIP_NET_OPT=${SKIP_NET_OPT:-options/base/network_g/skip_denoise_net_nopad_large.yaml}
SKIP_SAVE=${SKIP_SAVE:-results/raw10_distill_compare/skip}

BIN_PATHS=(
    "${BIN_PATH_0:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_0000.bin}"
    "${BIN_PATH_1:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_1_noisy.bin}"
)

BLACK_LEVEL=${BLACK_LEVEL:-65}
WHITE_LEVEL=${WHITE_LEVEL:-1023}
HEIGHT=${HEIGHT:-720}
WIDTH=${WIDTH:-1280}
# 默认 ratio=100, 与教师/蒸馏训练 ratio_range 对齐.
# 想测低光增益用法时, 通过环境变量 RATIO=200 / RATIO=300 覆盖
RATIO=${RATIO:-100}
DEVICE=${DEVICE:-cuda}
CFA=${CFA:-RGGB}
GAMMA=${GAMMA:-2.2}
RESIDUAL_SCALE=${RESIDUAL_SCALE:-10}
ROI_SIZE=${ROI_SIZE:-256}

echo "=============================================="
echo "蒸馏效果对比 @ ratio=$RATIO"
echo "  distill no-skip : $DISTILL_MODEL"
echo "  plain   no-skip : $NOSKIP_MODEL"
echo "  skip            : $SKIP_MODEL"
echo "=============================================="

run_one() {
    local MODEL=$1 NET_OPT=$2 SAVE_BASE=$3 TAG=$4 BIN=$5
    [ ! -f "$MODEL" ] && echo "[WARN] 模型不存在, 跳过: $MODEL" && return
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
    run_one "$DISTILL_MODEL" "$DISTILL_NET_OPT" "$DISTILL_SAVE" "distill" "$BIN"
    run_one "$NOSKIP_MODEL"  "$NOSKIP_NET_OPT"  "$NOSKIP_SAVE"  "noskip"  "$BIN"
    run_one "$SKIP_MODEL"    "$SKIP_NET_OPT"    "$SKIP_SAVE"    "skip"    "$BIN"
done

echo ""
echo "完成:"
echo "  distill: $DISTILL_SAVE"
echo "  noskip : $NOSKIP_SAVE"
echo "  skip   : $SKIP_SAVE"
