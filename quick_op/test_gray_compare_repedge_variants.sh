#!/bin/bash
# ============================================================
# 灰度对比可视化: PlainRepEdge vs PlainRepEdge+Dilated (+ noskip 参考)
# ============================================================
# 同一推理脚本, 三个模型, 同一份 packed RAW10 .bin, ratio=5 (与之前
# noskip / skip 测试一致, 可直接横向对比).
#
# 三个模型:
#   - noskip_nopad_large            (基线, 之前已有结果)
#   - plain_repedge                 (本次新训, 无下采样, dilations=1)
#   - plain_repedge_dilated         (本次新训, dilations=[1,2,4])
#
# 用法:
#   bash quick_op/test_gray_compare_repedge_variants.sh
# 可选环境变量:
#   RATIO=5 BIN_PATH_0=... BIN_PATH_1=... SKIP_NOSKIP=1 bash ...
# ============================================================
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

# ---------- noskip 基线 ----------
NOSKIP_MODEL=${NOSKIP_MODEL:-experiments/noskip_nopad_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
NOSKIP_NET_OPT=${NOSKIP_NET_OPT:-options/base/network_g/no_skip_denoise_net_nopad_large.yaml}
NOSKIP_SAVE=${NOSKIP_SAVE:-results/raw10_gray_compare_repedge/t-noskip_nopad_large}

# ---------- PlainRepEdge ----------
PR_MODEL=${PR_MODEL:-experiments/plain_repedge_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
PR_NET_OPT=${PR_NET_OPT:-experiments/plain_repedge_large_sensor10_ratio1-50_480x640/models/plain_repedge_denoise_net_deploy.yaml}
PR_SAVE=${PR_SAVE:-results/raw10_gray_compare_repedge/t-plain_repedge}

# ---------- PlainRepEdge + dilations=[1,2,4] ----------
PRD_MODEL=${PRD_MODEL:-experiments/plain_repedge_dilated_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
PRD_NET_OPT=${PRD_NET_OPT:-experiments/plain_repedge_dilated_large_sensor10_ratio1-50_480x640/models/plain_repedge_dilated_denoise_net_deploy.yaml}
PRD_SAVE=${PRD_SAVE:-results/raw10_gray_compare_repedge/t-plain_repedge_dilated}

# ---------- 输入 bin ----------
BIN_PATHS=(
    "${BIN_PATH_0:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_0000.bin}"
    "${BIN_PATH_1:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_1_noisy.bin}"
)

BLACK_LEVEL=${BLACK_LEVEL:-65}
WHITE_LEVEL=${WHITE_LEVEL:-1023}
HEIGHT=${HEIGHT:-720}
WIDTH=${WIDTH:-1280}
RATIO=${RATIO:-5}
DEVICE=${DEVICE:-cuda}
CFA=${CFA:-RGGB}
GAMMA=${GAMMA:-2.2}
RESIDUAL_SCALE=${RESIDUAL_SCALE:-10}
ROI_SIZE=${ROI_SIZE:-256}

SKIP_NOSKIP=${SKIP_NOSKIP:-1}   # 默认跑 noskip 作参考, 设 0 跳过

echo "=============================================="
echo "PlainRepEdge / Dilated (+ noskip) 灰度对比"
echo "  ratio          : $RATIO"
echo "  bins           : ${#BIN_PATHS[@]}"
echo "  include_noskip : $SKIP_NOSKIP"
echo "=============================================="

run_one() {
    local MODEL=$1 NET_OPT=$2 SAVE_BASE=$3 TAG=$4 BIN=$5
    [ ! -f "$MODEL" ] && echo "[WARN] 模型不存在, skip: $MODEL" && return 0
    [ ! -f "$NET_OPT" ] && echo "[WARN] 网络配置不存在, skip: $NET_OPT" && return 0
    local NAME=$(basename "$BIN" .bin)
    local SAVE_PATH="$SAVE_BASE/$NAME"
    mkdir -p "$SAVE_PATH"
    echo "  [$TAG] $NAME"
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
        --output_tag "${TAG}_r${RATIO}" 2>&1 | tail -8
}

for BIN in "${BIN_PATHS[@]}"; do
    [ ! -f "$BIN" ] && echo "[WARN] bin 不存在, skip: $BIN" && continue
    echo ""
    echo "========== $BIN @ ratio=$RATIO =========="
    [ "$SKIP_NOSKIP" = "1" ] && run_one "$NOSKIP_MODEL" "$NOSKIP_NET_OPT" "$NOSKIP_SAVE" "noskip" "$BIN"
    run_one "$PR_MODEL"  "$PR_NET_OPT"  "$PR_SAVE"  "plain_repedge"         "$BIN"
    run_one "$PRD_MODEL" "$PRD_NET_OPT" "$PRD_SAVE" "plain_repedge_dilated" "$BIN"
done

echo ""
echo "完成. 可视化输出根目录:"
echo "  results/raw10_gray_compare_repedge/"
[ "$SKIP_NOSKIP" = "1" ] && echo "  - noskip:                $NOSKIP_SAVE"
echo "  - plain_repedge:         $PR_SAVE"
echo "  - plain_repedge_dilated: $PRD_SAVE"
