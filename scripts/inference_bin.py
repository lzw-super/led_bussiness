"""
对 .bin 格式的 RAW 图像进行降噪推理

.bin 文件格式：uint16 的 Bayer RAW 数据，尺寸由 --height 和 --width 指定
预处理流程：读取 bin → pack 为 4 通道 → 黑白电平归一化 → 模型推理 → depack → demosaic 输出 RGB

使用方法:
python scripts/inference_bin.py \
    -p experiments/xxx/models/net_g_latest_deploy.pth \
    -opt options/base/network_g/no_skip_denoise_net_v2.yaml \
    --bin_path /path/to/tdm_in_0000.bin \
    --save_path results/bin_inference/ \
    --black_level 15 \
    --white_level 255 \
    --height 1280 \
    --width 720 \
    --ratio 1 \
    --bps 16
"""

import argparse
import os

import cv2
import numpy as np
import torch

from led.archs import build_network
from led.data.raw_utils import pack_raw_bayer, depack_raw_bayer
from led.utils.options import yaml_load


def load_network(net, load_path, param_key='params'):
    load_net = torch.load(load_path, map_location=lambda storage, loc: storage)
    if param_key is not None:
        if param_key not in load_net and 'params' in load_net:
            param_key = 'params'
            print(f'[提示] 未找到 {param_key}，使用 params')
        load_net = load_net[param_key]
    print(f'加载模型: {load_path}, param_key=[{param_key}]')

    from copy import deepcopy
    for k, v in deepcopy(load_net).items():
        if k.startswith('module.'):
            load_net[k[7:]] = v
            load_net.pop(k)

    net.load_state_dict(load_net, strict=True)
    return net


def read_bin_raw(bin_path, height, width, dtype='uint8'):
    """读取 .bin 文件为 2D Bayer 数组

    Args:
        bin_path: bin 文件路径
        height: 图像高度
        width: 图像宽度
        dtype: 数据类型 ('uint8' 或 'uint16')
    """
    np_dtype = np.uint8 if dtype == 'uint8' else np.uint16
    raw = np.fromfile(bin_path, dtype=np_dtype)
    expected_size = height * width
    if raw.size != expected_size:
        raise ValueError(
            f'bin 文件大小不匹配: 期望 {expected_size} ({height}x{width}, {dtype}), 实际 {raw.size}'
        )
    raw = raw.reshape(height, width)
    return raw


def pack_bayer_rggb(raw_2d):
    """将 RGGB Bayer 模式的 2D RAW 数据 pack 为 4 通道

    Bayer 排列 (RGGB):
        R  G1
        G2 B

    pack 后形状: (4, H//2, W//2)
    通道顺序: [R, G1, B, G2]
    """
    return np.stack([
        raw_2d[0::2, 0::2],  # R
        raw_2d[0::2, 1::2],  # G1
        raw_2d[1::2, 1::2],  # B
        raw_2d[1::2, 0::2],  # G2
    ], axis=0).astype(np.float32)


def depack_bayer_rggb(raw_4ch):
    """将 4 通道 packed 数据还原为 RGGB Bayer 2D 数组（保持输入 dtype）"""
    _, H, W = raw_4ch.shape
    out = np.zeros((H * 2, W * 2), dtype=raw_4ch.dtype)
    out[0::2, 0::2] = raw_4ch[0]  # R
    out[0::2, 1::2] = raw_4ch[1]  # G1
    out[1::2, 1::2] = raw_4ch[2]  # B
    out[1::2, 0::2] = raw_4ch[3]  # G2
    return out


def simple_demosaic_rggb(bayer_2d):
    """简单的 RGGB demosaic: 双线性插值生成 RGB 图像

    Args:
        bayer_2d: (H, W) uint8 或 uint16 Bayer 数据

    Returns:
        (H, W, 3) 同 dtype 的 RGB 图像
    """
    # OpenCV BG2RGB 对应 sensor RGGB 排列 (R 在 (0,0))
    rgb = cv2.cvtColor(bayer_2d, cv2.COLOR_BAYER_BG2RGB)
    return rgb


def make_annotated_comparison(orig_img, denoised_img, left_label='Original', right_label='Denoised', title=''):
    """生成带标注的对比图

    在拼接图顶部添加标题栏，左右两侧分别标注标签，中间用白色竖线分隔。

    Args:
        orig_img: (H, W, 3) uint8 原始图像
        denoised_img: (H, W, 3) uint8 降噪图像
        left_label: 左侧标签文字
        right_label: 右侧标签文字
        title: 顶部标题文字

    Returns:
        (H+bar_h, 2W, 3) uint8 带标注的对比图
    """
    h, w = orig_img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.6, w / 800)
    font_thickness = max(1, int(font_scale * 1.5))

    # 标题栏高度
    title_bar_h = int(40 * font_scale) if title else 0
    label_bar_h = int(36 * font_scale)

    # 创建标题栏
    bar_h = title_bar_h + label_bar_h
    full_w = w * 2
    bar = np.zeros((bar_h, full_w, 3), dtype=np.uint8)
    bar[:] = (40, 40, 40)  # 深灰背景

    # 绘制标题
    y_offset = 0
    if title:
        (tw, th), _ = cv2.getTextSize(title, font, font_scale * 0.8, font_thickness)
        cv2.putText(bar, title, ((full_w - tw) // 2, y_offset + title_bar_h - int(10 * font_scale)),
                    font, font_scale * 0.8, (200, 200, 200), font_thickness, cv2.LINE_AA)
        y_offset = title_bar_h

    # 绘制左右标签
    (lw, lh), _ = cv2.getTextSize(left_label, font, font_scale, font_thickness)
    cv2.putText(bar, left_label, ((w - lw) // 2, y_offset + label_bar_h - int(8 * font_scale)),
                font, font_scale, (0, 200, 255), font_thickness, cv2.LINE_AA)  # 黄色

    (rw, rh), _ = cv2.getTextSize(right_label, font, font_scale, font_thickness)
    cv2.putText(bar, right_label, (w + (w - rw) // 2, y_offset + label_bar_h - int(8 * font_scale)),
                font, font_scale, (0, 255, 0), font_thickness, cv2.LINE_AA)  # 绿色

    # 中间竖线分隔
    cv2.line(bar, (w, 0), (w, bar_h), (255, 255, 255), 2)

    # 拼接
    comparison = np.vstack([bar, np.hstack([orig_img, denoised_img])])
    # 图像中间也画分隔线
    cv2.line(comparison, (w, bar_h), (w, bar_h + h), (255, 255, 255), 2)

    return comparison


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description='对 .bin 格式 RAW 图像进行降噪推理')
    parser.add_argument('-p', '--pretrained_network', type=str, required=True,
                        help='模型权重路径 (.pth)')
    parser.add_argument('-opt', '--network_options', type=str, required=True,
                        help='网络架构配置文件 (YAML)')
    parser.add_argument('--bin_path', type=str, required=True,
                        help='输入 .bin 文件路径')
    parser.add_argument('--save_path', type=str, default='results/bin_inference',
                        help='输出保存路径')
    parser.add_argument('--black_level', type=int, default=15,
                        help='黑电平值。默认: 15')
    parser.add_argument('--white_level', type=int, default=255,
                        help='白电平值。默认: 255')
    parser.add_argument('--height', type=int, default=1280,
                        help='RAW 图像高度。默认: 1280')
    parser.add_argument('--width', type=int, default=720,
                        help='RAW 图像宽度。默认: 720')
    parser.add_argument('--dtype', type=str, default='uint8', choices=['uint8', 'uint16'],
                        help='bin 文件数据类型。默认: uint8')
    parser.add_argument('--bayer_pattern', type=str, default='RGGB',
                        help='Bayer 排列模式，当前仅支持 RGGB。默认: RGGB')
    parser.add_argument('--ratio', type=float, default=1.0,
                        help='数字增益倍数。默认: 1.0')
    parser.add_argument('--bps', type=int, default=16, choices=[8, 16],
                        help='输出位深度。默认: 16')
    parser.add_argument('--skip_repnr', action='store_true',
                        help='跳过 RepNR 架构构建，直接以普通网络加载')
    args = parser.parse_args()

    # 参数校验
    if args.height % 2 != 0 or args.width % 2 != 0:
        raise ValueError(f'RAW 图像高宽必须为偶数，收到 {args.height}x{args.width}')
    # NoSkipDenoiseNet 有 3 个 MaxPool2d (stride=8)，输入尺寸需能被 8 整除
    if args.height % 8 != 0 or args.width % 8 != 0:
        raise ValueError(f'输入尺寸需能被 8 整除，收到 {args.height}x{args.width}')

    print('=' * 60)
    print('.bin RAW 图像降噪推理')
    print('=' * 60)
    print(f'  输入文件: {args.bin_path}')
    print(f'  RAW 尺寸: {args.height}x{args.width}')
    print(f'  黑/白电平: {args.black_level}/{args.white_level}')
    print(f'  增益倍数: {args.ratio}')
    print(f'  Bayer 模式: {args.bayer_pattern}')

    # 1. 读取 bin 文件
    print('\n读取 .bin 文件...')
    raw_2d = read_bin_raw(args.bin_path, args.height, args.width, dtype=args.dtype)
    print(f'  RAW 数据类型: {raw_2d.dtype}, 范围: [{raw_2d.min()}, {raw_2d.max()}]')

    # 2. Pack 为 4 通道
    raw_4ch = pack_bayer_rggb(raw_2d)  # (4, H//2, W//2)
    print(f'  Packed 尺寸: {raw_4ch.shape}')

    # 3. 归一化 (黑电平减去, 白电平归一化)
    black_level = np.float32(args.black_level)
    white_level = np.float32(args.white_level)
    raw_normalized = (raw_4ch - black_level) / (white_level - black_level)
    raw_normalized = np.clip(raw_normalized, 0.0, 1.0)

    # 4. 应用增益
    raw_ratio = np.clip(raw_normalized * args.ratio, 0.0, 1.0)

    # 5. 构建模型
    print('\n构建模型...')
    opt_dict = yaml_load(args.network_options)
    network_g = build_network(opt_dict['network_g'])

    is_repnr_model = 'repnr_opt' in opt_dict and not args.skip_repnr
    if is_repnr_model:
        from led.archs.repnr_utils import build_repnr_arch_from_base
        repnr_opt = opt_dict['repnr_opt']
        network_g = build_repnr_arch_from_base(network_g, **repnr_opt)
        param_key = 'params'
    else:
        param_key = 'params'

    # 检查是否有 params_deploy
    load_net_temp = torch.load(args.pretrained_network, map_location='cpu')
    if 'params_deploy' in load_net_temp:
        param_key = 'params_deploy'
    del load_net_temp

    load_network(network_g, args.pretrained_network, param_key=param_key)

    # 如果是 RepNR 模型，执行 deploy
    if is_repnr_model:
        from led.archs.repnr_utils import RepNRBase
        if isinstance(network_g, RepNRBase):
            print('  执行 RepNR deploy 转换...')
            network_g = network_g.deploy()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    network_g = network_g.to(device).eval()

    total_params = sum(p.numel() for p in network_g.parameters())
    print(f'  模型参数量: {total_params:,d}')
    print(f'  推理设备: {device}')

    # 6. 推理
    print('\n开始推理...')
    input_tensor = torch.from_numpy(raw_ratio[np.newaxis]).contiguous().to(device)  # (1, 4, H//2, W//2)
    print(f'  输入张量尺寸: {input_tensor.shape}')

    result = network_g(input_tensor)
    result = result.clip(0, 1).cpu().numpy()[0]  # (4, H//2, W//2)
    print(f'  输出张量尺寸: {result.shape}')
    print(f'  输出值范围: [{result.min():.4f}, {result.max():.4f}]')

    # 7. 反归一化 + depack
    # 注意：原始数据是 8-bit (0-255)，但输出 PNG 是 16-bit (0-65535)
    # 需要将归一化的 [0, 1] 值缩放到目标位深的全范围，否则保存为 16-bit PNG 会显得很暗
    if args.bps == 16:
        out_max = 65535
    else:
        out_max = 255
    out_dtype = np.uint16 if args.bps == 16 else np.uint8

    result_scaled = np.clip(result * out_max, 0, out_max).astype(out_dtype)
    bayer_denoised = depack_bayer_rggb(result_scaled).astype(out_dtype)  # (H, W)
    print(f'  Denoised Bayer 尺寸: {bayer_denoised.shape}, 范围: [{bayer_denoised.min()}, {bayer_denoised.max()}]')

    # 原始图像也 depack 用于对比（同样缩放到目标位深）
    raw_ratio_scaled = np.clip(raw_ratio * out_max, 0, out_max).astype(out_dtype)
    bayer_original = depack_bayer_rggb(raw_ratio_scaled).astype(out_dtype)

    # 8. Demosaic + 保存
    os.makedirs(args.save_path, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.bin_path))[0]

    # 降噪后 RGB
    rgb_denoised = simple_demosaic_rggb(bayer_denoised)
    denoised_path = os.path.join(args.save_path, f'{base_name}_denoised.png')
    cv2.imwrite(denoised_path, rgb_denoised)
    print(f'\n  降噪图像已保存: {denoised_path}')

    # 原始 RGB（仅应用增益，未降噪）
    rgb_original = simple_demosaic_rggb(bayer_original)
    original_path = os.path.join(args.save_path, f'{base_name}_original.png')
    cv2.imwrite(original_path, rgb_original)
    print(f'  原始图像已保存: {original_path}')

    # 拼接对比图（带标注）
    if rgb_denoised.dtype == np.uint16:
        orig_display = (rgb_original / 257).astype(np.uint8)
        denoised_display = (rgb_denoised / 257).astype(np.uint8)
    else:
        orig_display = rgb_original.copy()
        denoised_display = rgb_denoised.copy()

    comparison = make_annotated_comparison(
        orig_display, denoised_display,
        left_label=f'Original (Ratio={args.ratio:g}x)',
        right_label='Denoised',
        title=f'File: {base_name}  |  BL={args.black_level}  WL={args.white_level}  Ratio={args.ratio:g}x',
    )
    comparison_path = os.path.join(args.save_path, f'{base_name}_comparison.png')
    cv2.imwrite(comparison_path, comparison)
    print(f'  对比图像已保存: {comparison_path}')

    print('\n' + '=' * 60)
    print('推理完成!')
    print('=' * 60)


if __name__ == '__main__':
    main()
