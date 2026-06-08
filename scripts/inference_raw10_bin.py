"""
Run denoising on one packed MIPI RAW10 Bayer .bin file.

This script combines RAW10 unpacking, RGGB 4-channel preprocessing, model
inference, and visual output generation for quick validation.
"""

import argparse
import os
from copy import deepcopy

import cv2
import numpy as np
import torch

from led.archs import build_network
from led.utils.options import yaml_load


def unpack_raw10_mipi(bin_path, width=1280, height=720):
    buf = np.fromfile(bin_path, dtype=np.uint8)
    expected = width * height * 5 // 4
    if buf.size != expected:
        raise ValueError(f"RAW10 size mismatch: got {buf.size} bytes, expected {expected}")

    p = buf.reshape(-1, 5).astype(np.uint16)
    b0, b1, b2, b3, b4 = p[:, 0], p[:, 1], p[:, 2], p[:, 3], p[:, 4]

    raw = np.empty(width * height, dtype=np.uint16)
    raw[0::4] = (b0 << 2) | (b4 & 0x03)
    raw[1::4] = (b1 << 2) | ((b4 >> 2) & 0x03)
    raw[2::4] = (b2 << 2) | ((b4 >> 4) & 0x03)
    raw[3::4] = (b3 << 2) | ((b4 >> 6) & 0x03)
    return raw.reshape(height, width)


# Bayer CFA 排布表
# 每个值是一个 dict, 描述 4 个颜色 (R, G1, B, G2) 在 2x2 单元里的 (y, x) 位置
# 同时给出 OpenCV demosaic 时应当使用的常量 (OpenCV 的命名以 [1,1] 位置颜色为锚)
CFA_LAYOUTS = {
    "RGGB": {
        "R":  (0, 0),
        "G1": (0, 1),
        "G2": (1, 0),
        "B":  (1, 1),
        "cv2_code": cv2.COLOR_BAYER_BG2BGR,  # OpenCV: BG ↔ RGGB
    },
    "BGGR": {
        "B":  (0, 0),
        "G1": (0, 1),
        "G2": (1, 0),
        "R":  (1, 1),
        "cv2_code": cv2.COLOR_BAYER_RG2BGR,
    },
    "GRBG": {
        "G1": (0, 0),
        "R":  (0, 1),
        "B":  (1, 0),
        "G2": (1, 1),
        "cv2_code": cv2.COLOR_BAYER_GB2BGR,
    },
    "GBRG": {
        "G1": (0, 0),
        "B":  (0, 1),
        "R":  (1, 0),
        "G2": (1, 1),
        "cv2_code": cv2.COLOR_BAYER_GR2BGR,
    },
}


def pack_bayer_by_cfa(raw_2d, cfa):
    """按 CFA 排布将 2D Bayer 拆成 (4, H/2, W/2), 通道顺序固定为 [R, G1, B, G2]."""
    layout = CFA_LAYOUTS[cfa]
    (ry, rx)   = layout["R"]
    (g1y, g1x) = layout["G1"]
    (by, bx)   = layout["B"]
    (g2y, g2x) = layout["G2"]
    return np.stack(
        [
            raw_2d[ry::2,  rx::2],
            raw_2d[g1y::2, g1x::2],
            raw_2d[by::2,  bx::2],
            raw_2d[g2y::2, g2x::2],
        ],
        axis=0,
    ).astype(np.float32)


def depack_bayer_by_cfa(raw_4ch, cfa):
    """将 (4, H/2, W/2) 还原为 2D Bayer, 像素位置遵循 CFA 排布."""
    layout = CFA_LAYOUTS[cfa]
    _, height, width = raw_4ch.shape
    out = np.zeros((height * 2, width * 2), dtype=raw_4ch.dtype)
    (ry, rx)   = layout["R"]
    (g1y, g1x) = layout["G1"]
    (by, bx)   = layout["B"]
    (g2y, g2x) = layout["G2"]
    out[ry::2,  rx::2]  = raw_4ch[0]
    out[g1y::2, g1x::2] = raw_4ch[1]
    out[by::2,  bx::2]  = raw_4ch[2]
    out[g2y::2, g2x::2] = raw_4ch[3]
    return out


def bayer_demosaic_bgr(bayer_2d, cfa):
    """根据 CFA 调用对应的 OpenCV demosaic, 返回 BGR."""
    return cv2.cvtColor(bayer_2d, CFA_LAYOUTS[cfa]["cv2_code"])


def load_network(net, load_path, param_key=None):
    checkpoint = torch.load(load_path, map_location="cpu")
    if param_key is not None:
        state = checkpoint[param_key]
    elif "params_deploy" in checkpoint:
        param_key = "params_deploy"
        state = checkpoint[param_key]
    elif "params" in checkpoint:
        param_key = "params"
        state = checkpoint[param_key]
    else:
        state = checkpoint
        param_key = "<root>"

    for key, value in deepcopy(state).items():
        if key.startswith("module."):
            state[key[7:]] = value
            state.pop(key)

    net.load_state_dict(state, strict=True)
    print(f"加载模型: {load_path}, param_key=[{param_key}]")


def get_checkpoint_state(load_path, param_key=None):
    checkpoint = torch.load(load_path, map_location="cpu")
    if param_key is not None:
        return checkpoint[param_key], param_key
    if "params_deploy" in checkpoint:
        return checkpoint["params_deploy"], "params_deploy"
    if "params" in checkpoint:
        return checkpoint["params"], "params"
    return checkpoint, "<root>"


def state_looks_like_repnr(state):
    return any(
        key.endswith("main_weight")
        or ".main_weight" in key
        or key.endswith("align_weights")
        or ".align_weights" in key
        for key in state.keys()
    )


def channel_stats(raw_4ch):
    flat = raw_4ch.reshape(4, -1)
    return {
        "mean": flat.mean(axis=1),
        "median": np.median(flat, axis=1),
        "p99": np.percentile(flat, 99, axis=1),
    }


def format_stats(stats):
    return (
        f"mean={np.round(stats['mean'], 4).tolist()}, "
        f"median={np.round(stats['median'], 4).tolist()}, "
        f"p99={np.round(stats['p99'], 4).tolist()}"
    )


def gray_world_gains(raw_4ch, gain_clip=8.0):
    means = channel_stats(raw_4ch)["mean"]
    green = max(float((means[1] + means[3]) * 0.5), 1e-6)
    gains = np.array(
        [
            green / max(float(means[0]), 1e-6),
            1.0,
            green / max(float(means[2]), 1e-6),
            1.0,
        ],
        dtype=np.float32,
    )
    return np.clip(gains, 1.0 / gain_clip, gain_clip)


def parse_wb_gains(text):
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if len(values) == 3:
        return np.array([values[0], values[1], values[2], values[1]], dtype=np.float32)
    if len(values) == 4:
        return np.array(values, dtype=np.float32)
    raise ValueError("--manual_wb_gains expects 3 values (R,G,B) or 4 values (R,G1,B,G2)")


def apply_channel_gains(raw_4ch, gains):
    return np.clip(raw_4ch * gains.reshape(4, 1, 1), 0.0, 1.0)


def parse_black_level(text, default=65):
    """支持单值 '65' 或四通道 '64,65,65,64' 形式, 返回 shape=(4,1,1)."""
    if text is None or text == "":
        values = [default] * 4
    else:
        values = [float(v.strip()) for v in str(text).split(",") if v.strip()]
        if len(values) == 1:
            values = values * 4
        if len(values) != 4:
            raise ValueError(f"black_level expects 1 or 4 values, got: {text}")
    return np.array(values, dtype=np.float32).reshape(4, 1, 1)


def parse_white_level(text, default=1023):
    if text is None or text == "":
        values = [default] * 4
    else:
        values = [float(v.strip()) for v in str(text).split(",") if v.strip()]
        if len(values) == 1:
            values = values * 4
        if len(values) != 4:
            raise ValueError(f"white_level expects 1 or 4 values, got: {text}")
    return np.array(values, dtype=np.float32).reshape(4, 1, 1)


def raw4_to_bgr(raw_4ch, out_max, out_dtype, cfa, wb_gains=None, gamma=1.0):
    """将 (4, H/2, W/2) 的 packed Bayer 渲染成 BGR uint8/uint16.

    渲染顺序: 通道增益(白平衡) -> demosaic -> gamma 校正 -> 量化.
    传入的 raw_4ch 期望已经归一化到 [0, 1].
    """
    img = np.clip(raw_4ch, 0.0, 1.0).astype(np.float32)
    if wb_gains is not None:
        img = np.clip(img * wb_gains.reshape(4, 1, 1), 0.0, 1.0)

    bayer_float = depack_bayer_by_cfa(img, cfa)
    # demosaic 之前需要先把数据放回整数域, 否则 cv2 会按浮点处理(部分模式不支持)
    bayer_int = np.clip(bayer_float * out_max, 0, out_max).astype(out_dtype)
    bgr = bayer_demosaic_bgr(bayer_int, cfa)

    if gamma is not None and gamma != 1.0:
        bgr_norm = bgr.astype(np.float32) / float(out_max)
        bgr_norm = np.clip(bgr_norm, 0.0, 1.0) ** (1.0 / gamma)
        bgr = np.clip(bgr_norm * out_max, 0, out_max).astype(out_dtype)
    return bgr


def save_visual_triplet(save_path, output_stem, suffix, original_bgr, denoised_bgr, title):
    suffix = f"_{suffix}" if suffix else ""
    original_path = os.path.join(save_path, f"{output_stem}_original{suffix}.png")
    denoised_path = os.path.join(save_path, f"{output_stem}_denoised{suffix}.png")
    comparison_path = os.path.join(save_path, f"{output_stem}_comparison{suffix}.png")
    cv2.imwrite(original_path, original_bgr)
    cv2.imwrite(denoised_path, denoised_bgr)
    cv2.imwrite(comparison_path, make_comparison(original_bgr, denoised_bgr, title))
    print(f"original{suffix}: {original_path}")
    print(f"denoised{suffix}: {denoised_path}")
    print(f"comparison{suffix}: {comparison_path}")


def make_comparison(original, denoised, title):
    if original.dtype == np.uint16:
        original = (original / 257).astype(np.uint8)
    if denoised.dtype == np.uint16:
        denoised = (denoised / 257).astype(np.uint8)

    height, width = original.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.6, width / 800)
    thickness = max(1, int(font_scale * 1.5))
    title_h = int(40 * font_scale)
    label_h = int(36 * font_scale)
    bar_h = title_h + label_h
    bar = np.full((bar_h, width * 2, 3), 40, dtype=np.uint8)

    (tw, _), _ = cv2.getTextSize(title, font, font_scale * 0.8, thickness)
    cv2.putText(
        bar,
        title,
        ((width * 2 - tw) // 2, title_h - int(10 * font_scale)),
        font,
        font_scale * 0.8,
        (210, 210, 210),
        thickness,
        cv2.LINE_AA,
    )

    for x0, label, color in (
        (0, "Original", (0, 200, 255)),
        (width, "Denoised", (0, 255, 0)),
    ):
        (lw, _), _ = cv2.getTextSize(label, font, font_scale, thickness)
        cv2.putText(
            bar,
            label,
            (x0 + (width - lw) // 2, title_h + label_h - int(8 * font_scale)),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    comparison = np.vstack([bar, np.hstack([original, denoised])])
    cv2.line(comparison, (width, 0), (width, bar_h + height), (255, 255, 255), 2)
    return comparison


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Validate a denoising model on one packed RAW10 bin")
    parser.add_argument("-p", "--pretrained_network", required=True, help="Model checkpoint path")
    parser.add_argument("-opt", "--network_options", required=True, help="Network YAML path")
    parser.add_argument("--bin_path", required=True, help="Packed MIPI RAW10 bin")
    parser.add_argument("--save_path", default="results/raw10_bin_validation", help="Output directory")
    parser.add_argument(
        "--black_level",
        type=str,
        default="65",
        help="Black level. 单值 '65' 或四通道 '64,65,65,64'.",
    )
    parser.add_argument(
        "--white_level",
        type=str,
        default="1023",
        help="White level. 单值 '1023' 或四通道.",
    )
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--ratio", type=float, default=1.0)
    parser.add_argument("--bps", type=int, default=8, choices=[8, 16])
    parser.add_argument("--output_tag", default="", help="Suffix tag used in output filenames and titles")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--save_preprocessed", action="store_true")
    parser.add_argument(
        "--cfa",
        default="RGGB",
        choices=list(CFA_LAYOUTS.keys()),
        help="Bayer CFA 排布 (左上像素角度的颜色顺序), 决定 pack/depack/demosaic.",
    )
    parser.add_argument(
        "--static_wb_gains",
        default="",
        help=(
            "可视化前应用的静态 WB 增益, 'R,G,B' 或 'R,G1,B,G2'. 留空表示不做 WB."
            " 推荐根据 sensor 标定值传入, 例如 '1.9,1.0,1.7'."
        ),
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=2.2,
        help="可视化时应用的 gamma 校正 (>0). 1.0 表示线性输出.",
    )
    parser.add_argument(
        "--wb_vis",
        default="grayworld",
        choices=["none", "grayworld", "manual", "both"],
        help="Save additional white-balanced visualizations.",
    )
    parser.add_argument(
        "--wb_reference",
        default="original",
        choices=["original", "denoised", "separate"],
        help="Reference image used to compute gray-world WB gains.",
    )
    parser.add_argument(
        "--manual_wb_gains",
        default="",
        help="Manual WB gains as R,G,B or R,G1,B,G2, used when --wb_vis is manual/both.",
    )
    parser.add_argument("--wb_gain_clip", type=float, default=8.0, help="Clip gray-world WB gains.")
    args = parser.parse_args()

    if args.height % 8 != 0 or args.width % 8 != 0:
        raise ValueError(f"height/width must be divisible by 8, got {args.height}x{args.width}")

    black_level = parse_black_level(args.black_level)
    white_level = parse_white_level(args.white_level)
    if np.any(white_level <= black_level):
        raise ValueError(f"white_level must be greater than black_level, got BL={black_level.flatten()}, WL={white_level.flatten()}")

    static_wb_gains = parse_wb_gains(args.static_wb_gains) if args.static_wb_gains else None

    os.makedirs(args.save_path, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.bin_path))[0]
    output_stem = f"{base_name}_{args.output_tag}" if args.output_tag else base_name
    title_name = f"{base_name} [{args.output_tag}]" if args.output_tag else base_name

    print("=" * 60)
    print("RAW10 bin 模型验证")
    print("=" * 60)
    print(f"输入: {args.bin_path}")
    print(f"输出: {args.save_path}")
    if args.output_tag:
        print(f"标签: {args.output_tag}")
    print(
        f"尺寸: {args.width}x{args.height}, "
        f"BL={black_level.flatten().tolist()}, WL={white_level.flatten().tolist()}, "
        f"ratio={args.ratio:g}, cfa={args.cfa}, gamma={args.gamma}"
    )
    if static_wb_gains is not None:
        print(f"静态 WB 增益(R,G1,B,G2): {np.round(static_wb_gains, 4).tolist()}")

    raw = unpack_raw10_mipi(args.bin_path, args.width, args.height)
    raw_4ch = pack_bayer_by_cfa(raw, args.cfa)
    raw_norm = np.clip(
        (raw_4ch - black_level) / (white_level - black_level),
        0.0,
        1.0,
    ).astype(np.float32)
    model_input = np.clip(raw_norm * np.float32(args.ratio), 0.0, 1.0).astype(np.float32)
    print(f"RAW10 范围: [{raw.min()}, {raw.max()}], packed={raw_4ch.shape}, input_mean={model_input.mean():.4f}")
    print(f"输入四通道统计(R,G1,B,G2): {format_stats(channel_stats(model_input))}")

    if args.save_preprocessed:
        prep_path = os.path.join(args.save_path, f"{output_stem}_preprocessed.npz")
        np.savez_compressed(
            prep_path,
            raw10=raw,
            packed_raw=raw_4ch,
            normalized=raw_norm,
            model_input=model_input,
            black_level=black_level,
            white_level=white_level,
            ratio=args.ratio,
            cfa=args.cfa,
        )
        print(f"预处理文件: {prep_path}")

    opt = yaml_load(args.network_options)
    checkpoint_state, checkpoint_param_key = get_checkpoint_state(args.pretrained_network)
    is_repnr_train_weight = state_looks_like_repnr(checkpoint_state)
    use_repnr = ("repnr_opt" in opt) and is_repnr_train_weight

    net = build_network(opt["network_g"])
    if use_repnr:
        from led.archs.repnr_utils import RepNRBase, build_repnr_arch_from_base

        net = build_repnr_arch_from_base(net, **opt["repnr_opt"])
        load_network(net, args.pretrained_network, param_key=checkpoint_param_key)
        if isinstance(net, RepNRBase):
            print("执行 RepNR deploy 转换...")
            net = net.deploy()
    else:
        load_network(net, args.pretrained_network, param_key=checkpoint_param_key if checkpoint_param_key != "<root>" else None)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    net = net.to(device).eval()
    print(f"设备: {device}, 参数量: {sum(p.numel() for p in net.parameters()):,d}")

    output = net(torch.from_numpy(model_input[None]).contiguous().to(device)).clip(0, 1).cpu().numpy()[0]
    print(f"输出范围: [{output.min():.4f}, {output.max():.4f}]")
    print(f"输出四通道统计(R,G1,B,G2): {format_stats(channel_stats(output))}")

    out_max = 65535 if args.bps == 16 else 255
    out_dtype = np.uint16 if args.bps == 16 else np.uint8
    # 默认渲染: 应用静态 WB(如果有) + gamma 校正, demosaic 按 CFA 走
    original_bgr = raw4_to_bgr(
        model_input, out_max, out_dtype, args.cfa, wb_gains=static_wb_gains, gamma=args.gamma
    )
    denoised_bgr = raw4_to_bgr(
        output, out_max, out_dtype, args.cfa, wb_gains=static_wb_gains, gamma=args.gamma
    )
    wb_tag = "with_wb" if static_wb_gains is not None else "no_wb"
    save_visual_triplet(
        args.save_path,
        output_stem,
        "",
        original_bgr,
        denoised_bgr,
        f"{title_name} | {wb_tag} | CFA={args.cfa} γ={args.gamma} Ratio={args.ratio:g}x",
    )

    if args.wb_vis in ("grayworld", "both"):
        if args.wb_reference == "original":
            original_gains = gray_world_gains(model_input, args.wb_gain_clip)
            denoised_gains = original_gains
        elif args.wb_reference == "denoised":
            denoised_gains = gray_world_gains(output, args.wb_gain_clip)
            original_gains = denoised_gains
        else:
            original_gains = gray_world_gains(model_input, args.wb_gain_clip)
            denoised_gains = gray_world_gains(output, args.wb_gain_clip)
        print(
            "Gray-world WB gains "
            f"original={np.round(original_gains, 4).tolist()}, "
            f"denoised={np.round(denoised_gains, 4).tolist()}, "
            f"reference={args.wb_reference}"
        )
        original_wb = raw4_to_bgr(
            model_input, out_max, out_dtype, args.cfa, wb_gains=original_gains, gamma=args.gamma
        )
        denoised_wb = raw4_to_bgr(
            output, out_max, out_dtype, args.cfa, wb_gains=denoised_gains, gamma=args.gamma
        )
        save_visual_triplet(
            args.save_path,
            output_stem,
            f"wb_grayworld_{args.wb_reference}",
            original_wb,
            denoised_wb,
            f"{title_name} | gray-world WB({args.wb_reference}) γ={args.gamma} | Ratio={args.ratio:g}x",
        )

    if args.wb_vis in ("manual", "both"):
        if not args.manual_wb_gains:
            raise ValueError("--manual_wb_gains is required when --wb_vis is manual or both")
        manual_gains = parse_wb_gains(args.manual_wb_gains)
        print(f"Manual WB gains: {np.round(manual_gains, 4).tolist()}")
        original_manual = raw4_to_bgr(
            model_input, out_max, out_dtype, args.cfa, wb_gains=manual_gains, gamma=args.gamma
        )
        denoised_manual = raw4_to_bgr(
            output, out_max, out_dtype, args.cfa, wb_gains=manual_gains, gamma=args.gamma
        )
        save_visual_triplet(
            args.save_path,
            output_stem,
            "wb_manual",
            original_manual,
            denoised_manual,
            f"{title_name} | manual WB γ={args.gamma} | Ratio={args.ratio:g}x",
        )

    print("=" * 60)


if __name__ == "__main__":
    main()
