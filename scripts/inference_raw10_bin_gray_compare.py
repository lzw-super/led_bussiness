"""灰度对比可视化:对比模型去噪前后效果。

对一个 packed MIPI RAW10 .bin 或相机 RAW(DNG/ARW) 跑模型推理,然后产出灰度域可视化:
  1. 原图 / 去噪图 / 残差(放大) 三联灰度对比 (大图)
  2. 4 个 packed 通道(R/G1/B/G2)各自的灰度对比 (诊断噪声分布)
  3. 局部 ROI 放大对比 (默认中心 256x256)

灰度的好处: 不受 WB/CCM/gamma 影响, 能更直接地反映模型对噪声的抑制力。
"""

from __future__ import annotations

import argparse
import os
import sys
from copy import deepcopy

import cv2
import numpy as np
import torch

# 确保以脚本方式直接运行时也能 import 同目录下的 inference_raw10_bin
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from led.archs import build_network
from led.utils.options import yaml_load

# 复用 inference_raw10_bin 中的辅助函数,避免代码重复
from inference_raw10_bin import (
    CFA_LAYOUTS,
    bayer_demosaic_bgr,
    channel_stats,
    depack_bayer_by_cfa,
    format_stats,
    get_checkpoint_state,
    load_network,
    pack_bayer_by_cfa,
    parse_black_level,
    parse_white_level,
    state_looks_like_repnr,
    unpack_raw10_mipi,
)


CHANNEL_NAMES = ["R", "G1", "B", "G2"]


def to_uint8_gray(x_norm: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """将 [0,1] 浮点数组按可选 gamma 转 uint8 灰度。"""
    x = np.clip(x_norm.astype(np.float32), 0.0, 1.0)
    if gamma != 1.0 and gamma > 0:
        x = x ** (1.0 / float(gamma))
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def normalize_residual(residual: np.ndarray, scale: float) -> np.ndarray:
    """把残差 (-1, 1) 映射到 0-255 灰度,以 127 为中性,scale 控制放大倍率。"""
    amplified = np.clip(residual.astype(np.float32) * float(scale), -1.0, 1.0)
    vis = (amplified * 127.5 + 127.5)
    return np.clip(vis, 0, 255).astype(np.uint8)


def packed_to_gray(packed_norm: np.ndarray) -> np.ndarray:
    """把归一化的 packed [4,h,w] 转为 2D 灰度(取 4 通道平均, 与 Bayer 全分辨率近似)。"""
    return np.mean(packed_norm, axis=0)


def packed_to_full_bayer_gray(packed_norm: np.ndarray, cfa: str) -> np.ndarray:
    """把 [4,h,w] depack 回原始 Bayer 2D, 再 demosaic 取灰度。这是更真实的全分辨率灰度。"""
    bayer_int = np.clip(packed_norm * 65535.0, 0, 65535).astype(np.uint16)
    bayer_2d = depack_bayer_by_cfa(bayer_int, cfa)
    bgr = bayer_demosaic_bgr(bayer_2d, cfa)
    # OpenCV BGR 转灰度
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # 转回 0..1 浮点以便统一后续 gamma/拼接逻辑
    return gray.astype(np.float32) / 65535.0


def raw_pattern_to_cfa(raw_pattern: np.ndarray) -> str:
    """Convert rawpy's 2x2 color-index pattern to an RGGB/BGGR/GRBG/GBRG string."""
    color_names = {0: "R", 1: "G", 2: "B", 3: "G"}
    cfa = "".join(color_names[int(v)] for v in np.asarray(raw_pattern).reshape(-1))
    if cfa not in CFA_LAYOUTS:
        raise ValueError(f"Unsupported rawpy CFA pattern {np.asarray(raw_pattern).tolist()} -> {cfa}")
    return cfa


def resize_packed_channels(
    raw_4ch: np.ndarray,
    target_height: int,
    target_width: int,
    interpolation: str = "nearest",
) -> np.ndarray:
    """Resize packed Bayer channels independently, preserving channel semantics."""
    if target_height <= 0 or target_width <= 0:
        return raw_4ch
    if raw_4ch.shape[1] == target_height and raw_4ch.shape[2] == target_width:
        return raw_4ch

    interp_map = {
        "nearest": cv2.INTER_NEAREST,
        "area": cv2.INTER_AREA,
        "linear": cv2.INTER_LINEAR,
    }
    if interpolation not in interp_map:
        raise ValueError(f"Unsupported interpolation: {interpolation}")

    resized = np.empty((4, target_height, target_width), dtype=np.float32)
    for ci in range(4):
        resized[ci] = cv2.resize(
            raw_4ch[ci].astype(np.float32),
            (target_width, target_height),
            interpolation=interp_map[interpolation],
        )
    return resized


def load_camera_raw_input(
    raw_path: str,
    target_packed_height: int = 0,
    target_packed_width: int = 0,
    resize_interpolation: str = "nearest",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, dict]:
    """Read DNG/ARW/etc. with rawpy and return Bayer + packed data for this script."""
    try:
        import rawpy
    except ImportError as exc:
        raise ImportError("读取 DNG/ARW 需要安装 rawpy") from exc

    raw_obj = rawpy.imread(raw_path)
    try:
        raw_visible = raw_obj.raw_image_visible.copy()
        raw_pattern = raw_obj.raw_pattern.copy()
        cfa = raw_pattern_to_cfa(raw_pattern)

        if raw_visible.shape[0] % 2 == 1:
            raw_visible = raw_visible[:-1]
        if raw_visible.shape[1] % 2 == 1:
            raw_visible = raw_visible[:, :-1]

        raw_4ch = pack_bayer_by_cfa(raw_visible, cfa)
        original_packed_shape = raw_4ch.shape
        raw_4ch = resize_packed_channels(
            raw_4ch,
            target_packed_height,
            target_packed_width,
            interpolation=resize_interpolation,
        )

        black_level = np.array(raw_obj.black_level_per_channel, dtype=np.float32)
        if black_level.size == 1:
            black_level = np.repeat(black_level, 4)
        if black_level.size != 4:
            raise ValueError(f"Unsupported black_level_per_channel: {black_level}")
        black_level = black_level.reshape(4, 1, 1)

        if raw_obj.camera_white_level_per_channel is not None:
            white_level = np.array(raw_obj.camera_white_level_per_channel, dtype=np.float32)
        else:
            white_level = np.array(raw_obj.white_level, dtype=np.float32)
        if white_level.size == 1:
            white_level = np.repeat(white_level, 4)
        if white_level.size != 4:
            raise ValueError(f"Unsupported camera white level: {white_level}")
        white_level = white_level.reshape(4, 1, 1)

        raw_for_vis = depack_bayer_by_cfa(raw_4ch.astype(np.float32), cfa)
        metadata = {
            "cfa": cfa,
            "raw_pattern": raw_pattern.tolist(),
            "original_visible_shape": tuple(raw_visible.shape),
            "original_packed_shape": tuple(original_packed_shape),
            "packed_shape": tuple(raw_4ch.shape),
            "resize_interpolation": resize_interpolation,
        }
        return raw_for_vis, raw_4ch, black_level, white_level, cfa, metadata
    finally:
        raw_obj.close()


def _to_display_bgr(image: np.ndarray, max_side: int = 1600) -> np.ndarray:
    """Convert BGR uint8/uint16 image to display-friendly uint8 and optionally downscale."""
    if image.dtype == np.uint16:
        out = (image / 257).astype(np.uint8)
    elif image.dtype == np.uint8:
        out = image.copy()
    else:
        out = np.clip(image, 0, 255).astype(np.uint8)

    if max_side and max_side > 0:
        h, w = out.shape[:2]
        scale = min(1.0, float(max_side) / float(max(h, w)))
        if scale < 1.0:
            out = cv2.resize(out, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return out


def add_label_bar_bgr(images: list[np.ndarray], labels: list[str], title: str = "") -> np.ndarray:
    """将多张同高 BGR 图横向拼接, 顶部加标题/标签条。输入 uint8 BGR。"""
    assert len(images) == len(labels) and len(images) > 0
    h = images[0].shape[0]
    if any(im.shape[0] != h for im in images):
        raise ValueError("RGB comparison images must have the same height")

    widths = [im.shape[1] for im in images]
    total_w = sum(widths)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.6, total_w / 1800)
    thickness = max(1, int(font_scale * 1.5))
    title_h = int(40 * font_scale) if title else 0
    label_h = int(36 * font_scale)
    bar_h = title_h + label_h
    bar = np.full((bar_h, total_w, 3), 40, dtype=np.uint8)

    if title:
        (tw, _), _ = cv2.getTextSize(title, font, font_scale * 0.75, thickness)
        cv2.putText(
            bar,
            title,
            ((total_w - tw) // 2, title_h - int(10 * font_scale)),
            font,
            font_scale * 0.75,
            (220, 220, 220),
            thickness,
            cv2.LINE_AA,
        )

    x = 0
    for w, label in zip(widths, labels):
        (lw, _), _ = cv2.getTextSize(label, font, font_scale, thickness)
        cv2.putText(
            bar,
            label,
            (x + (w - lw) // 2, title_h + label_h - int(8 * font_scale)),
            font,
            font_scale,
            (0, 255, 200),
            thickness,
            cv2.LINE_AA,
        )
        x += w

    full = np.vstack([bar, np.hstack(images)])
    x = 0
    for w in widths[:-1]:
        x += w
        cv2.line(full, (x, 0), (x, bar_h + h), (255, 255, 255), 2)
    return full


def camera_raw_to_bgr(
    raw_path: str,
    packed_norm: np.ndarray,
    black_level: np.ndarray,
    white_level: np.ndarray,
    cfa: str,
    output_bps: int = 16,
) -> np.ndarray:
    """Postprocess normalized packed Bayer to camera-WB BGR, following image_process_sub.py."""
    try:
        import rawpy
    except ImportError as exc:
        raise ImportError("读取 DNG/ARW 需要安装 rawpy") from exc

    raw_obj = rawpy.imread(raw_path)
    try:
        raw_visible = raw_obj.raw_image_visible
        even_h = raw_visible.shape[0] - raw_visible.shape[0] % 2
        even_w = raw_visible.shape[1] - raw_visible.shape[1] % 2
        packed_h = even_h // 2
        packed_w = even_w // 2

        raw_linear = packed_norm.astype(np.float32) * (white_level - black_level) + black_level
        raw_linear = np.clip(raw_linear, 0, np.max(white_level)).astype(np.uint16)

        if raw_linear.shape[1] != packed_h or raw_linear.shape[2] != packed_w:
            resized = np.empty((4, packed_h, packed_w), dtype=np.uint16)
            for ci in range(4):
                resized[ci] = cv2.resize(
                    raw_linear[ci],
                    (packed_w, packed_h),
                    interpolation=cv2.INTER_NEAREST,
                )
            raw_linear = resized

        bayer = depack_bayer_by_cfa(raw_linear, cfa).astype(raw_visible.dtype, copy=False)
        raw_visible[:even_h, :even_w] = bayer
        rgb = raw_obj.postprocess(
            use_camera_wb=True,
            half_size=False,
            no_auto_bright=True,
            output_bps=output_bps,
        )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    finally:
        raw_obj.close()


def save_camera_raw_rgb_visuals(
    raw_path: str,
    model_input: np.ndarray,
    output: np.ndarray,
    black_level: np.ndarray,
    white_level: np.ndarray,
    cfa: str,
    save_path: str,
    output_stem: str,
    title_name: str,
    ratio: float,
    output_bps: int,
    compare_max_side: int,
) -> None:
    """Save color visualizations for DNG/ARW inputs, using rawpy camera postprocess."""
    original_bgr = camera_raw_to_bgr(raw_path, model_input, black_level, white_level, cfa, output_bps)
    denoised_bgr = camera_raw_to_bgr(raw_path, output, black_level, white_level, cfa, output_bps)

    original_path = os.path.join(save_path, f"{output_stem}_rgb_original.png")
    denoised_path = os.path.join(save_path, f"{output_stem}_rgb_denoised.png")
    cv2.imwrite(original_path, original_bgr)
    cv2.imwrite(denoised_path, denoised_bgr)

    original_vis = _to_display_bgr(original_bgr, compare_max_side)
    denoised_vis = _to_display_bgr(denoised_bgr, compare_max_side)
    absdiff = cv2.absdiff(original_vis, denoised_vis)
    diff_gray = cv2.cvtColor(absdiff, cv2.COLOR_BGR2GRAY)
    diff_vis = cv2.applyColorMap(diff_gray, cv2.COLORMAP_INFERNO)

    compare = add_label_bar_bgr(
        [original_vis, denoised_vis, diff_vis],
        ["Original RGB (input x ratio)", "Denoised RGB", "AbsDiff"],
        title=f"{title_name} | camera RGB | ratio={ratio:g}x",
    )
    compare_path = os.path.join(save_path, f"{output_stem}_rgb_compare.png")
    cv2.imwrite(compare_path, compare)

    print(f"RGB 原图: {original_path}")
    print(f"RGB 去噪: {denoised_path}")
    print(f"RGB 对比: {compare_path}")


def add_label_bar(images: list[np.ndarray], labels: list[str], title: str = "") -> np.ndarray:
    """将多张同高灰度图横向拼接, 顶部加标题/标签条。输入 uint8 灰度, 输出 uint8 BGR。"""
    assert len(images) == len(labels) and len(images) > 0
    h = images[0].shape[0]
    # 把灰度转为 3 通道,便于在彩色文本下统一处理
    bgr_imgs = [cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) for im in images]
    widths = [im.shape[1] for im in bgr_imgs]
    total_w = sum(widths)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.6, total_w / 1600)
    thickness = max(1, int(font_scale * 1.5))
    title_h = int(40 * font_scale) if title else 0
    label_h = int(36 * font_scale)
    bar_h = title_h + label_h
    bar = np.full((bar_h, total_w, 3), 40, dtype=np.uint8)

    if title:
        (tw, _), _ = cv2.getTextSize(title, font, font_scale * 0.8, thickness)
        cv2.putText(
            bar,
            title,
            ((total_w - tw) // 2, title_h - int(10 * font_scale)),
            font,
            font_scale * 0.8,
            (210, 210, 210),
            thickness,
            cv2.LINE_AA,
        )

    x = 0
    for w, label in zip(widths, labels):
        (lw, _), _ = cv2.getTextSize(label, font, font_scale, thickness)
        cv2.putText(
            bar,
            label,
            (x + (w - lw) // 2, title_h + label_h - int(8 * font_scale)),
            font,
            font_scale,
            (0, 255, 200),
            thickness,
            cv2.LINE_AA,
        )
        x += w

    stitched = np.hstack(bgr_imgs)
    full = np.vstack([bar, stitched])
    # 在每条分界线画白色竖线
    x = 0
    for w in widths[:-1]:
        x += w
        cv2.line(full, (x, 0), (x, bar_h + h), (255, 255, 255), 2)
    return full


def crop_center(im: np.ndarray, crop_h: int, crop_w: int) -> np.ndarray:
    h, w = im.shape[:2]
    crop_h = min(crop_h, h)
    crop_w = min(crop_w, w)
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    return im[y0:y0 + crop_h, x0:x0 + crop_w]


def channel_diff_metrics(noisy: np.ndarray, clean: np.ndarray) -> dict:
    """逐通道 L1/std 等统计,辅助判断噪声抑制程度。"""
    diff = noisy - clean
    return {
        "abs_mean": np.mean(np.abs(diff), axis=(1, 2)),
        "std": np.std(diff, axis=(1, 2)),
        "noisy_std": np.std(noisy, axis=(1, 2)),
        "clean_std": np.std(clean, axis=(1, 2)),
    }


def format_diff(d: dict) -> str:
    return (
        f"abs_mean={np.round(d['abs_mean'], 5).tolist()}, "
        f"residual_std={np.round(d['std'], 5).tolist()}, "
        f"noisy_std={np.round(d['noisy_std'], 5).tolist()}, "
        f"denoised_std={np.round(d['clean_std'], 5).tolist()}"
    )


@torch.no_grad()
def run_inference(
    model_input: np.ndarray, network_options: str, pretrained_network: str, device_arg: str
) -> tuple[np.ndarray, torch.device, int]:
    opt = yaml_load(network_options)
    checkpoint_state, param_key = get_checkpoint_state(pretrained_network)
    is_repnr_train_weight = state_looks_like_repnr(checkpoint_state)
    use_repnr = ("repnr_opt" in opt) and is_repnr_train_weight

    net = build_network(opt["network_g"])
    if use_repnr:
        from led.archs.repnr_utils import RepNRBase, build_repnr_arch_from_base

        net = build_repnr_arch_from_base(net, **opt["repnr_opt"])
        load_network(net, pretrained_network, param_key=param_key)
        if isinstance(net, RepNRBase):
            print("执行 RepNR deploy 转换...")
            net = net.deploy()
    else:
        load_network(
            net,
            pretrained_network,
            param_key=param_key if param_key != "<root>" else None,
        )

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    net = net.to(device).eval()
    n_params = sum(p.numel() for p in net.parameters())

    inp = torch.from_numpy(model_input[None]).contiguous().to(device)
    out = net(inp).clip(0, 1).cpu().numpy()[0]
    return out, device, n_params


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="在一个 RAW10 bin 或相机 RAW(DNG/ARW) 上跑去噪并产出灰度域对比可视化"
    )
    parser.add_argument("-p", "--pretrained_network", required=True, help="模型 checkpoint 路径")
    parser.add_argument("-opt", "--network_options", required=True, help="网络 yaml 路径")
    parser.add_argument("--bin_path", default="", help="待测试的 packed MIPI RAW10 .bin")
    parser.add_argument("--raw_path", default="", help="待测试的相机 RAW 文件, 例如 .dng/.ARW")
    parser.add_argument("--save_path", default="results/raw10_gray_compare", help="输出目录")
    parser.add_argument("--black_level", type=str, default="65")
    parser.add_argument("--white_level", type=str, default="1023")
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--ratio", type=float, default=1.0)
    parser.add_argument(
        "--raw_target_packed_height",
        type=int,
        default=0,
        help="相机 RAW pack 后 resize 到的高度; 0 表示使用原始 packed 高度",
    )
    parser.add_argument(
        "--raw_target_packed_width",
        type=int,
        default=0,
        help="相机 RAW pack 后 resize 到的宽度; 0 表示使用原始 packed 宽度",
    )
    parser.add_argument(
        "--raw_resize_interpolation",
        default="nearest",
        choices=["nearest", "area", "linear"],
        help="相机 RAW packed 四通道 resize 插值方式",
    )
    parser.add_argument(
        "--raw_rgb_vis",
        action="store_true",
        help="对 --raw_path 输入额外保存 rawpy 后处理的彩色 RGB 对比图",
    )
    parser.add_argument(
        "--raw_rgb_only",
        action="store_true",
        help="与 --raw_rgb_vis 配合使用: camera RAW 只保存彩色 RGB, 不保存灰度图",
    )
    parser.add_argument(
        "--raw_output_bps",
        type=int,
        default=16,
        choices=[8, 16],
        help="camera RAW 彩色输出 PNG 位深",
    )
    parser.add_argument(
        "--rgb_compare_max_side",
        type=int,
        default=1600,
        help="RGB 对比图单张图显示长边上限, 0 表示不缩放",
    )
    parser.add_argument(
        "--cfa",
        default="RGGB",
        choices=list(CFA_LAYOUTS.keys()),
        help="Bayer CFA 排布",
    )
    parser.add_argument("--gamma", type=float, default=2.2, help="灰度可视化用的 gamma")
    parser.add_argument(
        "--residual_scale",
        type=float,
        default=10.0,
        help="残差(noisy-denoised)放大倍率, 越大越能看到细微噪声纹理",
    )
    parser.add_argument(
        "--roi_size",
        type=int,
        default=256,
        help="局部 ROI 边长(原始 Bayer 像素), 0 表示不输出 ROI 对比",
    )
    parser.add_argument("--output_tag", default="", help="输出文件名后缀")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--save_npz",
        action="store_true",
        help="同时保存 raw/model_input/output 的 npz, 便于后续再分析",
    )
    args = parser.parse_args()

    if bool(args.bin_path) == bool(args.raw_path):
        raise ValueError("必须且只能指定一个输入: --bin_path 或 --raw_path")

    if args.bin_path:
        if args.height % 8 != 0 or args.width % 8 != 0:
            raise ValueError(f"height/width 必须能被 8 整除, got {args.height}x{args.width}")
        input_path = args.bin_path
        input_kind = "RAW10 bin"
    else:
        input_path = args.raw_path
        input_kind = "camera RAW"

    os.makedirs(args.save_path, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    output_stem = f"{base_name}_{args.output_tag}" if args.output_tag else base_name
    title_name = f"{base_name} [{args.output_tag}]" if args.output_tag else base_name
    if args.raw_path and args.raw_rgb_only:
        vis_mode = "彩色 RGB"
    elif args.raw_path and args.raw_rgb_vis:
        vis_mode = "灰度 + 彩色 RGB"
    else:
        vis_mode = "灰度"

    print("=" * 60)
    print(f"{input_kind} 模型去噪 - {vis_mode}对比可视化")
    print("=" * 60)
    print(f"输入: {input_path}")
    print(f"输出: {args.save_path}")

    # ---------- Step 1: 解 RAW + 归一化 + ratio ----------
    if args.bin_path:
        black_level = parse_black_level(args.black_level)
        white_level = parse_white_level(args.white_level)
        if np.any(white_level <= black_level):
            raise ValueError(
                f"white_level 必须大于 black_level, BL={black_level.flatten()}, WL={white_level.flatten()}"
            )
        cfa = args.cfa
        raw = unpack_raw10_mipi(args.bin_path, args.width, args.height)
        raw_4ch = pack_bayer_by_cfa(raw, cfa)
        print(
            f"尺寸: {args.width}x{args.height}, "
            f"packed={raw_4ch.shape}, "
            f"BL={black_level.flatten().tolist()}, WL={white_level.flatten().tolist()}, "
            f"ratio={args.ratio:g}, cfa={cfa}, gamma={args.gamma}, "
            f"residual_scale={args.residual_scale}"
        )
        print(f"RAW10 范围: [{raw.min()}, {raw.max()}], packed={raw_4ch.shape}")
    else:
        raw, raw_4ch, black_level, white_level, cfa, raw_meta = load_camera_raw_input(
            args.raw_path,
            target_packed_height=args.raw_target_packed_height,
            target_packed_width=args.raw_target_packed_width,
            resize_interpolation=args.raw_resize_interpolation,
        )
        print(
            f"原始RAW尺寸: {raw_meta['original_visible_shape']}, "
            f"原始packed={raw_meta['original_packed_shape']}, 当前packed={raw_meta['packed_shape']}, "
            f"raw_pattern={raw_meta['raw_pattern']}, cfa={cfa}"
        )
        print(
            f"BL(auto)={black_level.flatten().tolist()}, WL(auto)={white_level.flatten().tolist()}, "
            f"ratio={args.ratio:g}, gamma={args.gamma}, residual_scale={args.residual_scale}, "
            f"resize={args.raw_resize_interpolation}"
        )
        print(f"RAW 范围(当前测试尺寸): [{raw.min():.1f}, {raw.max():.1f}], packed={raw_4ch.shape}")

    raw_norm = np.clip(
        (raw_4ch - black_level) / (white_level - black_level), 0.0, 1.0
    ).astype(np.float32)
    model_input = np.clip(raw_norm * np.float32(args.ratio), 0.0, 1.0).astype(np.float32)
    print(f"输入四通道统计(R,G1,B,G2): {format_stats(channel_stats(model_input))}")

    # ---------- Step 2: 推理 ----------
    output, device, n_params = run_inference(
        model_input, args.network_options, args.pretrained_network, args.device
    )
    print(f"设备: {device}, 参数量: {n_params:,d}")
    print(f"输出范围: [{output.min():.4f}, {output.max():.4f}]")
    print(f"输出四通道统计(R,G1,B,G2): {format_stats(channel_stats(output))}")
    print("去噪前后逐通道差异:")
    diff_stats = channel_diff_metrics(model_input, output)
    print(f"  {format_diff(diff_stats)}")

    if args.raw_path and args.raw_rgb_vis:
        save_camera_raw_rgb_visuals(
            args.raw_path,
            model_input,
            output,
            black_level,
            white_level,
            cfa,
            args.save_path,
            output_stem,
            title_name,
            args.ratio,
            args.raw_output_bps,
            args.rgb_compare_max_side,
        )

    if args.raw_path and args.raw_rgb_only:
        print("=" * 60)
        return

    # ---------- Step 3: 灰度可视化 (packed-channel-mean) ----------
    in_gray_norm = packed_to_gray(model_input)
    out_gray_norm = packed_to_gray(output)
    residual_norm = in_gray_norm - out_gray_norm

    in_gray = to_uint8_gray(in_gray_norm, args.gamma)
    out_gray = to_uint8_gray(out_gray_norm, args.gamma)
    residual_gray = normalize_residual(residual_norm, args.residual_scale)

    main_compare = add_label_bar(
        [in_gray, out_gray, residual_gray],
        ["Noisy (input x ratio)", "Denoised", f"Residual (x{args.residual_scale:g})"],
        title=(
            f"{title_name} | gray (channel-mean) | "
            f"γ={args.gamma} ratio={args.ratio:g}x"
        ),
    )
    main_path = os.path.join(args.save_path, f"{output_stem}_gray_compare.png")
    cv2.imwrite(main_path, main_compare)
    print(f"主对比: {main_path}")

    # ---------- Step 4: 全分辨率 demosaic 灰度对比 ----------
    in_full_norm = packed_to_full_bayer_gray(model_input, cfa)
    out_full_norm = packed_to_full_bayer_gray(output, cfa)
    in_full = to_uint8_gray(in_full_norm, args.gamma)
    out_full = to_uint8_gray(out_full_norm, args.gamma)
    full_compare = add_label_bar(
        [in_full, out_full],
        ["Noisy (full-res demosaic gray)", "Denoised (full-res demosaic gray)"],
        title=f"{title_name} | full-resolution Bayer gray | γ={args.gamma}",
    )
    full_path = os.path.join(args.save_path, f"{output_stem}_gray_full.png")
    cv2.imwrite(full_path, full_compare)
    print(f"全分辨率对比: {full_path}")

    # ---------- Step 5: 4 通道分通道灰度对比 ----------
    per_ch_rows = []
    for ci, name in enumerate(CHANNEL_NAMES):
        ch_in = to_uint8_gray(model_input[ci], args.gamma)
        ch_out = to_uint8_gray(output[ci], args.gamma)
        ch_res = normalize_residual(model_input[ci] - output[ci], args.residual_scale)
        row = add_label_bar(
            [ch_in, ch_out, ch_res],
            [f"{name} noisy", f"{name} denoised", f"{name} residual"],
            title=f"channel {name}",
        )
        per_ch_rows.append(row)
    # 4 个通道纵向拼
    per_ch = np.vstack(per_ch_rows)
    per_ch_path = os.path.join(args.save_path, f"{output_stem}_gray_per_channel.png")
    cv2.imwrite(per_ch_path, per_ch)
    print(f"分通道对比: {per_ch_path}")

    # ---------- Step 6: 局部 ROI 放大对比 ----------
    if args.roi_size and args.roi_size > 0:
        # ROI 在 packed 域是 roi_size/2; 取 channel-mean 灰度
        packed_roi = max(args.roi_size // 2, 16)
        in_roi = crop_center(in_gray_norm, packed_roi, packed_roi)
        out_roi = crop_center(out_gray_norm, packed_roi, packed_roi)
        res_roi = in_roi - out_roi

        in_roi_u8 = to_uint8_gray(in_roi, args.gamma)
        out_roi_u8 = to_uint8_gray(out_roi, args.gamma)
        res_roi_u8 = normalize_residual(res_roi, args.residual_scale)

        # 局部 4x 上采样,看清细节
        up = 4
        in_roi_u8 = cv2.resize(in_roi_u8, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
        out_roi_u8 = cv2.resize(out_roi_u8, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
        res_roi_u8 = cv2.resize(res_roi_u8, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)

        roi_compare = add_label_bar(
            [in_roi_u8, out_roi_u8, res_roi_u8],
            [
                f"Noisy ROI ({args.roi_size}x{args.roi_size}, x{up})",
                "Denoised ROI",
                f"Residual ROI (x{args.residual_scale:g})",
            ],
            title=f"{title_name} | center ROI gray | γ={args.gamma}",
        )
        roi_path = os.path.join(args.save_path, f"{output_stem}_gray_roi.png")
        cv2.imwrite(roi_path, roi_compare)
        print(f"局部 ROI: {roi_path}")

    if args.save_npz:
        npz_path = os.path.join(args.save_path, f"{output_stem}_arrays.npz")
        np.savez_compressed(
            npz_path,
            raw10=raw,
            packed_raw=raw_4ch,
            model_input=model_input,
            output=output,
            black_level=black_level,
            white_level=white_level,
            ratio=args.ratio,
            cfa=cfa,
            input_path=input_path,
            input_kind=input_kind,
        )
        print(f"原始数组: {npz_path}")

    print("=" * 60)


if __name__ == "__main__":
    main()
