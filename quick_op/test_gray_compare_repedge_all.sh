#!/bin/bash
# ============================================================
# 灰度对比可视化: 4 个嵌入式候选模型横向对比
# ============================================================
# 默认用较低 ratio 看模型自身引入的伪影; 相机 RAW 可用 RAW_RATIO 单独提亮,
# 例如 RAW_RATIO=70 bash quick_op/test_gray_compare_repedge_all.sh。
#
# 4 个模型:
#   - noskip_nopad_large            (基线)
#   - plain_repedge                 (无下采样, dilations=1)
#   - plain_repedge_dilated         (无下采样, dilations=[1,2,4])
#   - repedge_downsample            (downscale=2, 空间下采样)
# ============================================================
set -e

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python

# ---------- noskip 基线 ----------
NOSKIP_MODEL=${NOSKIP_MODEL:-experiments/noskip_nopad_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
NOSKIP_NET_OPT=${NOSKIP_NET_OPT:-options/base/network_g/no_skip_denoise_net_nopad_large.yaml}
NOSKIP_SAVE=${NOSKIP_SAVE:-results/raw10_gray_compare_repedge_ratio1/t-noskip_nopad_large}

# ---------- PlainRepEdge ----------
PR_MODEL=${PR_MODEL:-experiments/plain_repedge_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
PR_NET_OPT=${PR_NET_OPT:-experiments/plain_repedge_large_sensor10_ratio1-50_480x640/models/plain_repedge_denoise_net_deploy.yaml}
PR_SAVE=${PR_SAVE:-results/raw10_gray_compare_repedge_ratio1/t-plain_repedge}

# ---------- PlainRepEdge + dilations=[1,2,4] ----------
PRD_MODEL=${PRD_MODEL:-experiments/plain_repedge_dilated_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
PRD_NET_OPT=${PRD_NET_OPT:-experiments/plain_repedge_dilated_large_sensor10_ratio1-50_480x640/models/plain_repedge_dilated_denoise_net_deploy.yaml}
PRD_SAVE=${PRD_SAVE:-results/raw10_gray_compare_repedge_ratio1/t-plain_repedge_dilated}

# ---------- RepEdgeDownsample (downscale=2) ----------
RPU_MODEL=${RPU_MODEL:-experiments/repedge_downsample_large_sensor10_ratio1-50_480x640/models/net_g_latest_deploy.pth}
RPU_NET_OPT=${RPU_NET_OPT:-experiments/repedge_downsample_large_sensor10_ratio1-50_480x640/models/repedge_downsample_denoise_net_deploy.yaml}
RPU_SAVE=${RPU_SAVE:-results/raw10_gray_compare_repedge_ratio1/t-repedge_downsample}

BIN_PATHS=(
    "${BIN_PATH_0:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_0000.bin}"
    "${BIN_PATH_1:-/home/shared_files/datasets/led/fintune-dataset/tdm_in_raw10_1_noisy.bin}"
)

RAW_DIR=${RAW_DIR:-/home/shared_files/datasets/led/test_raw/mydata}
RAW_LIMIT=${RAW_LIMIT:-0}

BLACK_LEVEL=${BLACK_LEVEL:-65}
WHITE_LEVEL=${WHITE_LEVEL:-1023}
HEIGHT=${HEIGHT:-720}
WIDTH=${WIDTH:-1280}
RATIO=${RATIO:-3}
RAW_RATIO=${RAW_RATIO:-70}
DEVICE=${DEVICE:-cuda}
CFA=${CFA:-RGGB}
GAMMA=${GAMMA:-2.2}
RESIDUAL_SCALE=${RESIDUAL_SCALE:-10}
ROI_SIZE=${ROI_SIZE:-256}
RAW_TARGET_PACKED_HEIGHT=${RAW_TARGET_PACKED_HEIGHT:-$((HEIGHT / 2))}
RAW_TARGET_PACKED_WIDTH=${RAW_TARGET_PACKED_WIDTH:-$((WIDTH / 2))}
RAW_RESIZE_INTERP=${RAW_RESIZE_INTERP:-nearest}
RAW_OUTPUT_BPS=${RAW_OUTPUT_BPS:-16}
RGB_COMPARE_MAX_SIDE=${RGB_COMPARE_MAX_SIDE:-1600}

RAW_PATHS=()
if [ -d "$RAW_DIR" ]; then
    mapfile -t RAW_PATHS < <(
        find "$RAW_DIR" -maxdepth 1 -type f \
            \( -iname '*.dng' -o -iname '*.arw' -o -iname '*.raw' \) | sort
    )
    if [ "$RAW_LIMIT" -gt 0 ] && [ "${#RAW_PATHS[@]}" -gt "$RAW_LIMIT" ]; then
        RAW_PATHS=("${RAW_PATHS[@]:0:$RAW_LIMIT}")
    fi
else
    echo "[WARN] RAW_DIR 不存在, skip camera RAW: $RAW_DIR"
fi

echo "=============================================="
echo "PlainRepEdge / Dilated / RepEdgeDownsample / noskip 灰度对比"
echo "  ratio          : $RATIO"
echo "  raw ratio      : $RAW_RATIO"
echo "  bins           : ${#BIN_PATHS[@]}"
echo "  camera raws    : ${#RAW_PATHS[@]} ($RAW_DIR)"
echo "  raw packed size: ${RAW_TARGET_PACKED_HEIGHT}x${RAW_TARGET_PACKED_WIDTH}, interp=$RAW_RESIZE_INTERP"
echo "  raw rgb bps    : $RAW_OUTPUT_BPS, compare max side=$RGB_COMPARE_MAX_SIDE"
echo "=============================================="

run_one_bin() {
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
        --output_tag "${TAG}_r${RATIO}" 2>&1 | tail -6
}

run_one_raw() {
    local MODEL=$1 NET_OPT=$2 SAVE_BASE=$3 TAG=$4 RAW=$5
    [ ! -f "$MODEL" ] && echo "[WARN] 模型不存在, skip: $MODEL" && return 0
    [ ! -f "$NET_OPT" ] && echo "[WARN] 网络配置不存在, skip: $NET_OPT" && return 0
    local FILE=$(basename "$RAW")
    local NAME="${FILE%.*}"
    local SAVE_PATH="$SAVE_BASE/raw-$NAME"
    mkdir -p "$SAVE_PATH"
    echo "  [$TAG] $NAME"
    $PYTHON scripts/inference_raw10_bin_gray_compare.py \
        -p "$MODEL" \
        -opt "$NET_OPT" \
        --raw_path "$RAW" \
        --save_path "$SAVE_PATH" \
        --raw_target_packed_height "$RAW_TARGET_PACKED_HEIGHT" \
        --raw_target_packed_width "$RAW_TARGET_PACKED_WIDTH" \
        --raw_resize_interpolation "$RAW_RESIZE_INTERP" \
        --raw_rgb_vis \
        --raw_rgb_only \
        --raw_output_bps "$RAW_OUTPUT_BPS" \
        --rgb_compare_max_side "$RGB_COMPARE_MAX_SIDE" \
        --ratio "$RAW_RATIO" \
        --device "$DEVICE" \
        --gamma "$GAMMA" \
        --residual_scale "$RESIDUAL_SCALE" \
        --roi_size "$ROI_SIZE" \
        --output_tag "${TAG}_raw_r${RAW_RATIO}" 2>&1 | tail -8
}

for BIN in "${BIN_PATHS[@]}"; do
    [ ! -f "$BIN" ] && echo "[WARN] bin 不存在, skip: $BIN" && continue
    echo ""
    echo "========== $BIN @ ratio=$RATIO =========="
    run_one_bin "$NOSKIP_MODEL" "$NOSKIP_NET_OPT" "$NOSKIP_SAVE" "noskip"               "$BIN"
    run_one_bin "$PR_MODEL"    "$PR_NET_OPT"    "$PR_SAVE"    "plain_repedge"         "$BIN"
    run_one_bin "$PRD_MODEL"   "$PRD_NET_OPT"   "$PRD_SAVE"   "plain_repedge_dilated" "$BIN"
    run_one_bin "$RPU_MODEL"   "$RPU_NET_OPT"   "$RPU_SAVE"   "repedge_downsample"    "$BIN"
done

for RAW in "${RAW_PATHS[@]}"; do
    [ ! -f "$RAW" ] && echo "[WARN] raw 不存在, skip: $RAW" && continue
    echo ""
    echo "========== $RAW @ raw_ratio=$RAW_RATIO =========="
    run_one_raw "$NOSKIP_MODEL" "$NOSKIP_NET_OPT" "$NOSKIP_SAVE" "noskip"               "$RAW"
    run_one_raw "$PR_MODEL"    "$PR_NET_OPT"    "$PR_SAVE"    "plain_repedge"         "$RAW"
    run_one_raw "$PRD_MODEL"   "$PRD_NET_OPT"   "$PRD_SAVE"   "plain_repedge_dilated" "$RAW"
    run_one_raw "$RPU_MODEL"   "$RPU_NET_OPT"   "$RPU_SAVE"   "repedge_downsample"    "$RAW"
done

echo ""
echo "完成. 可视化输出根目录:"
echo "  results/raw10_gray_compare_repedge_ratio1/"
echo "  - noskip:                $NOSKIP_SAVE"
echo "  - plain_repedge:         $PR_SAVE"
echo "  - plain_repedge_dilated: $PRD_SAVE"
echo "  - repedge_downsample:    $RPU_SAVE"
echo ""
echo "相机 RAW 测试说明:"
echo "  RAW_DIR=$RAW_DIR"
echo "  RAW_TARGET_PACKED_HEIGHT=$RAW_TARGET_PACKED_HEIGHT"
echo "  RAW_TARGET_PACKED_WIDTH=$RAW_TARGET_PACKED_WIDTH"
echo "  RAW_RATIO=$RAW_RATIO"
echo "  RAW_OUTPUT_BPS=$RAW_OUTPUT_BPS"
echo "  RGB_COMPARE_MAX_SIDE=$RGB_COMPARE_MAX_SIDE"
echo "  RAW_LIMIT=$RAW_LIMIT (0 表示全部)"
