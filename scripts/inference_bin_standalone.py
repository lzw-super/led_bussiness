"""
独立部署推理脚本 - 仅需 pth 文件即可验证

完全独立运行，不依赖 led 包：
- 网络架构 (NoSkipDenoiseNetV2) 直接定义在本脚本中
- 无需 YAML 配置文件，参数通过命令行传入
- 支持 deploy 权重直接加载

使用方法:
python inference_bin_standalone.py \
    -p net_g_latest_deploy.pth \
    --bin_path tdm_in_0000.bin \
    --save_path results/output/ \
    --height 720 --width 1280 \
    --black_level 15 --white_level 255 \
    --ratio 10 --bps 8

参数说明:
-p          : deploy 权重文件路径 (.pth)
--bin_path  : 输入 .bin RAW 文件
--save_path : 输出目录
--height    : RAW 图像高度
--width     : RAW 图像宽度
--dtype     : bin 数据类型 (uint8 或 uint16)
--black_level: 黑电平值
--white_level: 白电平值
--ratio     : 数字增益倍数
--bps       : 输出位深度 (8 或 16)
"""

import argparse
import os

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ================================================================================
# 网络架构定义 - NoSkipDenoiseNetV2 (145k 参数)
# ================================================================================

class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride, padding,
            groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class NoSkipDenoiseNetV2(nn.Module):
    """无跨层连接的去噪网络 V2 - 145k 参数

    结构: 输入层 → 编码器(3层) → 瓶颈层 → 解码器(3层) → 输出层
    特点: 无 skip connection，使用深度可分离卷积减少参数
    """
    def __init__(self, inchannels=4, outchannels=4, channels=16):
        super().__init__()

        # 输入层
        self.input_conv = nn.Conv2d(inchannels, channels, 3, padding=1)

        # 编码器
        self.enc1 = DepthwiseSeparableConv(channels, channels * 2)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = DepthwiseSeparableConv(channels * 2, channels * 4)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = DepthwiseSeparableConv(channels * 4, channels * 6)
        self.pool3 = nn.MaxPool2d(2)

        # 瓶颈层: 空洞卷积 + 深度可分离卷积
        self.bottleneck = nn.Sequential(
            nn.Conv2d(channels * 6, channels * 6, 3, padding=2, dilation=2),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableConv(channels * 6, channels * 6),
            nn.LeakyReLU(0.2)
        )

        # 解码器
        self.up3 = nn.ConvTranspose2d(channels * 6, channels * 4, 2, stride=2)
        self.dec3 = DepthwiseSeparableConv(channels * 4, channels * 4)

        self.up2 = nn.ConvTranspose2d(channels * 4, channels * 2, 2, stride=2)
        self.dec2 = DepthwiseSeparableConv(channels * 2, channels * 2)

        self.up1 = nn.ConvTranspose2d(channels * 2, channels, 2, stride=2)
        self.dec1 = DepthwiseSeparableConv(channels, channels)

        # 输出层
        self.output_conv = nn.Conv2d(channels, outchannels, 1)

    def forward(self, x):
        # 编码器
        x = F.leaky_relu(self.input_conv(x), 0.2)
        enc1 = self.pool1(F.leaky_relu(self.enc1(x), 0.2))
        enc2 = self.pool2(F.leaky_relu(self.enc2(enc1), 0.2))
        enc3 = self.pool3(F.leaky_relu(self.enc3(enc2), 0.2))

        # 瓶颈层
        bn = self.bottleneck(enc3)

        # 解码器
        dec3 = F.leaky_relu(self.dec3(self.up3(bn)), 0.2)
        dec2 = F.leaky_relu(self.dec2(self.up2(dec3)), 0.2)
        dec1 = F.leaky_relu(self.dec1(self.up1(dec2)), 0.2)

        # 输出
        return self.output_conv(dec1)


# ================================================================================
# 数据处理函数
# ================================================================================

def read_bin_raw(bin_path, height, width, dtype='uint8'):
    np_dtype = np.uint8 if dtype == 'uint8' else np.uint16
    raw = np.fromfile(bin_path, dtype=np_dtype)
    expected = height * width
    if raw.size != expected:
        raise ValueError(f'bin 文件大小不匹配: 期望 {expected} ({height}x{width}), 实际 {raw.size}')
    return raw.reshape(height, width)


def pack_bayer_rggb(raw_2d):
    """RGGB Bayer → 4 通道 packed"""
    return np.stack([
        raw_2d[0::2, 0::2],  # R
        raw_2d[0::2, 1::2],  # G1
        raw_2d[1::2, 1::2],  # B
        raw_2d[1::2, 0::2],  # G2
    ], axis=0).astype(np.float32)


def depack_bayer_rggb(raw_4ch):
    """4 通道 packed → RGGB Bayer"""
    _, H, W = raw_4ch.shape
    out = np.zeros((H * 2, W * 2), dtype=raw_4ch.dtype)
    out[0::2, 0::2] = raw_4ch[0]
    out[0::2, 1::2] = raw_4ch[1]
    out[1::2, 1::2] = raw_4ch[2]
    out[1::2, 0::2] = raw_4ch[3]
    return out


def make_annotated_comparison(orig_img, denoised_img, left_label, right_label, title):
    """生成带标注的对比图"""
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


# ================================================================================
# 主函数
# ================================================================================

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description='独立部署推理 - 仅需 pth 文件')
    parser.add_argument('-p', '--pth', type=str, required=True, help='deploy 权重文件 (.pth)')
    parser.add_argument('--bin_path', type=str, required=True, help='输入 .bin RAW 文件')
    parser.add_argument('--save_path', type=str, default='results/standalone', help='输出目录')
    parser.add_argument('--height', type=int, default=720, help='RAW 高度')
    parser.add_argument('--width', type=int, default=1280, help='RAW 宽度')
    parser.add_argument('--dtype', type=str, default='uint8', choices=['uint8', 'uint16'], help='bin 数据类型')
    parser.add_argument('--black_level', type=int, default=15, help='黑电平')
    parser.add_argument('--white_level', type=int, default=255, help='白电平')
    parser.add_argument('--ratio', type=float, default=1.0, help='数字增益倍数')
    parser.add_argument('--bps', type=int, default=8, choices=[8, 16], help='输出位深度')
    args = parser.parse_args()

    # 输入尺寸校验
    if args.height % 8 != 0 or args.width % 8 != 0:
        raise ValueError(f'输入尺寸需能被 8 整除: {args.height}x{args.width}')

    print('=' * 60)
    print('独立部署推理 (无需 LED 代码库)')
    print('=' * 60)
    print(f'  权重: {args.pth}')
    print(f'  输入: {args.bin_path} ({args.height}x{args.width}, {args.dtype})')
    print(f'  黑/白电平: {args.black_level}/{args.white_level}')
    print(f'  增益: {args.ratio}x  输出: {args.bps}-bit')

    # 1. 读取 bin 并预处理
    raw_2d = read_bin_raw(args.bin_path, args.height, args.width, args.dtype)
    raw_4ch = pack_bayer_rggb(raw_2d)

    bl, wl = np.float32(args.black_level), np.float32(args.white_level)
    raw_norm = np.clip((raw_4ch - bl) / (wl - bl), 0.0, 1.0)
    raw_ratio = np.clip(raw_norm * args.ratio, 0.0, 1.0)
    print(f'  RAW 范围: [{raw_2d.min()}, {raw_2d.max()}] → 归一化均值: {raw_norm.mean():.3f}')

    # 2. 构建网络并加载权重
    model = NoSkipDenoiseNetV2(inchannels=4, outchannels=4, channels=16)

    state_dict = torch.load(args.pth, map_location='cpu')
    if 'params' in state_dict:
        state_dict = state_dict['params']
    # 移除 module. 前缀
    new_state = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state[k[7:]] = v
        else:
            new_state[k] = v
    model.load_state_dict(new_state, strict=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    print(f'  模型参数量: {params:,d}  设备: {device}')

    # 3. 推理
    input_tensor = torch.from_numpy(raw_ratio[np.newaxis]).contiguous().to(device)
    output = model(input_tensor).clip(0, 1).cpu().numpy()[0]
    print(f'  输出范围: [{output.min():.4f}, {output.max():.4f}]')

    # 4. 缩放 + depack + demosaic + 保存
    out_max = 65535 if args.bps == 16 else 255
    out_dtype = np.uint16 if args.bps == 16 else np.uint8

    result_scaled = np.clip(output * out_max, 0, out_max).astype(out_dtype)
    bayer_denoised = depack_bayer_rggb(result_scaled)

    raw_ratio_scaled = np.clip(raw_ratio * out_max, 0, out_max).astype(out_dtype)
    bayer_original = depack_bayer_rggb(raw_ratio_scaled)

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
        title=f'{base_name}  BL={args.black_level} WL={args.white_level}',
    )
    comp_path = os.path.join(args.save_path, f'{base_name}_comparison.png')
    cv2.imwrite(comp_path, comparison)
    print(f'  comparison: {comp_path}')

    print('=' * 60)
    print('推理完成!')


if __name__ == '__main__':
    main()