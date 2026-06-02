"""
对 .bin 格式 RAW 图像进行降噪推理（仅支持 deploy 权重）

与 inference_bin.py 的区别：
- 仅加载 deploy 后的纯净 pth 权重，无 RepNR 架构构建和 deploy 转换
- 脚本更轻量，启动更快，适合端侧部署场景

使用方法:
python scripts/inference_bin_deploy.py \
    -p experiments/xxx/models/net_g_latest_deploy.pth \
    -opt options/base/network_g/no_skip_denoise_net_v2.yaml \
    --bin_path /path/to/tdm_in_0000.bin \
    --save_path results/output/ \
    --black_level 15 \
    --white_level 255 \
    --height 720 \
    --width 1280 \
    --ratio 1 \
    --bps 8
"""

import argparse
import os

import cv2
import numpy as np
import torch

from led.archs import build_network
from led.utils.options import yaml_load


def load_network(net, load_path):
    """加载 deploy 权重（params 键）"""
    load_net = torch.load(load_path, map_location=lambda storage, loc: storage)
    if 'params' in load_net:
        load_net = load_net['params']
    print(f'加载模型: {load_path}')
    from copy import deepcopy
    for k, v in deepcopy(load_net).items():
        if k.startswith('module.'):
            load_net[k[7:]] = v
            load_net.pop(k)
    net.load_state_dict(load_net, strict=True)


def read_bin_raw(bin_path, height, width, dtype='uint8'):
    np_dtype = np.uint8 if dtype == 'uint8' else np.uint16
    raw = np.fromfile(bin_path, dtype=np_dtype)
    expected_size = height * width
    if raw.size != expected_size:
        raise ValueError(f'bin 文件大小不匹配: 期望 {expected_size} ({height}x{width}, {dtype}), 实际 {raw.size}')
    return raw.reshape(height, width)


def pack_bayer_rggb(raw_2d):
    return np.stack([
        raw_2d[0::2, 0::2],  # R
        raw_2d[0::2, 1::2],  # G1
        raw_2d[1::2, 1::2],  # B
        raw_2d[1::2, 0::2],  # G2
    ], axis=0).astype(np.float32)


def depack_bayer_rggb(raw_4ch):
    _, H, W = raw_4ch.shape
    out = np.zeros((H * 2, W * 2), dtype=raw_4ch.dtype)
    out[0::2, 0::2] = raw_4ch[0]
    out[0::2, 1::2] = raw_4ch[1]
    out[1::2, 1::2] = raw_4ch[2]
    out[1::2, 0::2] = raw_4ch[3]
    return out


def make_annotated_comparison(orig_img, denoised_img, left_label='Original', right_label='Denoised', title=''):
    h, w = orig_img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.6, w / 800)
    font_thickness = max(1, int(font_scale * 1.5))

    title_bar_h = int(40 * font_scale) if title else 0
    label_bar_h = int(36 * font_scale)

    bar_h = title_bar_h + label_bar_h
    full_w = w * 2
    bar = np.zeros((bar_h, full_w, 3), dtype=np.uint8)
    bar[:] = (40, 40, 40)

    y_offset = 0
    if title:
        (tw, _), _ = cv2.getTextSize(title, font, font_scale * 0.8, font_thickness)
        cv2.putText(bar, title, ((full_w - tw) // 2, y_offset + title_bar_h - int(10 * font_scale)),
                    font, font_scale * 0.8, (200, 200, 200), font_thickness, cv2.LINE_AA)
        y_offset = title_bar_h

    (lw, _), _ = cv2.getTextSize(left_label, font, font_scale, font_thickness)
    cv2.putText(bar, left_label, ((w - lw) // 2, y_offset + label_bar_h - int(8 * font_scale)),
                font, font_scale, (0, 200, 255), font_thickness, cv2.LINE_AA)

    (rw, _), _ = cv2.getTextSize(right_label, font, font_scale, font_thickness)
    cv2.putText(bar, right_label, (w + (w - rw) // 2, y_offset + label_bar_h - int(8 * font_scale)),
                font, font_scale, (0, 255, 0), font_thickness, cv2.LINE_AA)

    cv2.line(bar, (w, 0), (w, bar_h), (255, 255, 255), 2)

    comparison = np.vstack([bar, np.hstack([orig_img, denoised_img])])
    cv2.line(comparison, (w, bar_h), (w, bar_h + h), (255, 255, 255), 2)
    return comparison


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description='对 .bin RAW 图像降噪推理（仅 deploy 权重）')
    parser.add_argument('-p', '--pretrained_network', type=str, required=True, help='deploy 权重路径 (.pth)')
    parser.add_argument('-opt', '--network_options', type=str, required=True, help='网络架构配置文件 (YAML)')
    parser.add_argument('--bin_path', type=str, required=True, help='输入 .bin 文件路径')
    parser.add_argument('--save_path', type=str, default='results/bin_deploy', help='输出保存路径')
    parser.add_argument('--black_level', type=int, default=15, help='黑电平值。默认: 15')
    parser.add_argument('--white_level', type=int, default=255, help='白电平值。默认: 255')
    parser.add_argument('--height', type=int, default=720, help='RAW 图像高度。默认: 720')
    parser.add_argument('--width', type=int, default=1280, help='RAW 图像宽度。默认: 1280')
    parser.add_argument('--dtype', type=str, default='uint8', choices=['uint8', 'uint16'], help='bin 数据类型。默认: uint8')
    parser.add_argument('--ratio', type=float, default=1.0, help='数字增益倍数。默认: 1.0')
    parser.add_argument('--bps', type=int, default=8, choices=[8, 16], help='输出位深度。默认: 8')
    args = parser.parse_args()

    if args.height % 8 != 0 or args.width % 8 != 0:
        raise ValueError(f'输入尺寸需能被 8 整除，收到 {args.height}x{args.width}')

    print('=' * 60)
    print('.bin RAW 图像降噪推理 (deploy)')
    print('=' * 60)
    print(f'  输入: {args.bin_path}  ({args.height}x{args.width}, {args.dtype})')
    print(f'  黑/白电平: {args.black_level}/{args.white_level}')
    print(f'  增益: {args.ratio}x  输出: {args.bps}-bit')

    # 1. 读取 bin 并预处理
    raw_2d = read_bin_raw(args.bin_path, args.height, args.width, args.dtype)
    raw_4ch = pack_bayer_rggb(raw_2d)

    bl, wl = np.float32(args.black_level), np.float32(args.white_level)
    raw_norm = np.clip((raw_4ch - bl) / (wl - bl), 0.0, 1.0)
    raw_ratio = np.clip(raw_norm * args.ratio, 0.0, 1.0)
    print(f'  RAW 范围: [{raw_2d.min()}, {raw_2d.max()}] → 归一化均值: {raw_norm.mean():.3f}')

    # 2. 构建模型并加载 deploy 权重
    opt_dict = yaml_load(args.network_options)
    network_g = build_network(opt_dict['network_g'])
    load_network(network_g, args.pretrained_network)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    network_g = network_g.to(device).eval()
    total_params = sum(p.numel() for p in network_g.parameters())
    print(f'  模型参数量: {total_params:,d}  设备: {device}')

    # 3. 推理
    input_tensor = torch.from_numpy(raw_ratio[np.newaxis]).contiguous().to(device)
    result = network_g(input_tensor).clip(0, 1).cpu().numpy()[0]
    print(f'  输出范围: [{result.min():.4f}, {result.max():.4f}]')

    # 4. 缩放到目标位深 + depack + demosaic + 保存
    out_max = 65535 if args.bps == 16 else 255
    out_dtype = np.uint16 if args.bps == 16 else np.uint8

    result_scaled = np.clip(result * out_max, 0, out_max).astype(out_dtype)
    bayer_denoised = depack_bayer_rggb(result_scaled).astype(out_dtype)

    raw_ratio_scaled = np.clip(raw_ratio * out_max, 0, out_max).astype(out_dtype)
    bayer_original = depack_bayer_rggb(raw_ratio_scaled).astype(out_dtype)

    rgb_denoised = cv2.cvtColor(bayer_denoised, cv2.COLOR_BAYER_BG2RGB)
    rgb_original = cv2.cvtColor(bayer_original, cv2.COLOR_BAYER_BG2RGB)

    os.makedirs(args.save_path, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.bin_path))[0]

    for tag, rgb in [('denoised', rgb_denoised), ('original', rgb_original)]:
        path = os.path.join(args.save_path, f'{base_name}_{tag}.png')
        cv2.imwrite(path, rgb)
        print(f'  {tag}: {path}')

    # 对比图
    if rgb_denoised.dtype == np.uint16:
        orig_disp = (rgb_original / 257).astype(np.uint8)
        den_disp = (rgb_denoised / 257).astype(np.uint8)
    else:
        orig_disp = rgb_original.copy()
        den_disp = rgb_denoised.copy()

    comparison = make_annotated_comparison(
        orig_disp, den_disp,
        left_label=f'Original (Ratio={args.ratio:g}x)',
        right_label='Denoised',
        title=f'{base_name}  |  BL={args.black_level}  WL={args.white_level}  Ratio={args.ratio:g}x',
    )
    comp_path = os.path.join(args.save_path, f'{base_name}_comparison.png')
    cv2.imwrite(comp_path, comparison)
    print(f'  comparison: {comp_path}')

    print('=' * 60)
    print('推理完成!')


if __name__ == '__main__':
    main()
