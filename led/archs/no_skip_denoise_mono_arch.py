"""
单通道 Bayer Mosaic 去噪网络 (NoSkipDenoiseNetMono)
与 NoSkipDenoiseNetV2 骨架一致，仅输入/输出通道改为 1

================================================================================
参数量对比
================================================================================
| 模型                    | 输入通道 | 输出通道 | 参数量    | 模型大小 |
|------------------------|---------|---------|-----------|---------|
| NoSkipDenoiseNetV2     | 4       | 4       | 144,804   | 566 KB  |
| NoSkipDenoiseNetMono   | 1       | 1       | ~144,324  | ~564 KB |

================================================================================
NPU 算子兼容（全志 V85X/R853/MR527/T527/AI985）
================================================================================
✓ conv2d / depthwise_conv2d / deconvolution / max_pool / leaky_relu / pad / add
================================================================================
"""

from led.utils.registry import ARCH_REGISTRY

import torch
from torch import nn
from torch.nn import functional as F
from led.utils.model_info import print_model_info, calculate_flops


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


@ARCH_REGISTRY.register()
class NoSkipDenoiseNetMono(nn.Module):
    """单通道 Bayer Mosaic 去噪网络

    输入/输出: [B, 1, H, W]，H,W 任意（内部 pad 到 8 的倍数）
    推理 shape: 1x1x720x1280 (训练 1x1x256x256)

    通道阶梯 (channels=16):
        1 → 16 → 32 → 64 → 96 → 64 → 32 → 16 → 1
    """
    def __init__(self, inchannels=1, outchannels=1, channels=16) -> None:
        super().__init__()

        # 输入层: Conv2d(1 → 16)
        self.input_conv = nn.Conv2d(inchannels, channels, kernel_size=3, padding=1)

        # 编码器
        self.enc1 = DepthwiseSeparableConv(channels, channels * 2)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DepthwiseSeparableConv(channels * 2, channels * 4)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DepthwiseSeparableConv(channels * 4, channels * 6)
        self.pool3 = nn.MaxPool2d(2)

        # 瓶颈层
        self.bottleneck = nn.Sequential(
            nn.Conv2d(channels * 6, channels * 6, kernel_size=3, padding=2, dilation=2),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableConv(channels * 6, channels * 6),
            nn.LeakyReLU(0.2)
        )

        # 解码器
        self.up3 = nn.ConvTranspose2d(channels * 6, channels * 4, kernel_size=2, stride=2)
        self.dec3 = DepthwiseSeparableConv(channels * 4, channels * 4)
        self.up2 = nn.ConvTranspose2d(channels * 4, channels * 2, kernel_size=2, stride=2)
        self.dec2 = DepthwiseSeparableConv(channels * 2, channels * 2)
        self.up1 = nn.ConvTranspose2d(channels * 2, channels, kernel_size=2, stride=2)
        self.dec1 = DepthwiseSeparableConv(channels, channels)

        # 输出层: Conv2d(16 → 1)
        self.output_conv = nn.Conv2d(channels, outchannels, kernel_size=1)

    def _check_and_padding(self, x):
        """填充到能被 8 整除"""
        _, _, h, w = x.size()
        stride = 8
        dh, dw = -h % stride, -w % stride
        top_pad, left_pad = dh // 2, dw // 2
        self.crop_indices = (left_pad, w + left_pad, top_pad, h + top_pad)
        return F.pad(x, (left_pad, dw - left_pad, top_pad, dh - top_pad), mode="reflect")

    def _check_and_crop(self, x):
        """裁剪恢复原始尺寸"""
        left, right, top, bottom = self.crop_indices
        return x[:, :, top:bottom, left:right]

    def forward(self, x):
        x = self._check_and_padding(x)
        x = F.leaky_relu(self.input_conv(x), 0.2)
        enc1 = self.pool1(F.leaky_relu(self.enc1(x), 0.2))
        enc2 = self.pool2(F.leaky_relu(self.enc2(enc1), 0.2))
        enc3 = self.pool3(F.leaky_relu(self.enc3(enc2), 0.2))
        bn = self.bottleneck(enc3)
        dec3 = F.leaky_relu(self.dec3(self.up3(bn)), 0.2)
        dec2 = F.leaky_relu(self.dec2(self.up2(dec3)), 0.2)
        dec1 = F.leaky_relu(self.dec1(self.up1(dec2)), 0.2)
        out = self.output_conv(dec1)
        out = self._check_and_crop(out)
        return out


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _self_test():
    """模型自测：参数量 / FLOPs / 前向 shape

    直接 `python led/archs/no_skip_denoise_mono_arch.py` 会触发 ARCH_REGISTRY
    重复注册（因为 led/archs/__init__.py 已经自动 scan 过一次）。请用：
        python -c "from led.archs.no_skip_denoise_mono_arch import _self_test; _self_test()"
    """
    print("=" * 70)
    print("       NoSkipDenoiseNetMono 测试报告")
    print("=" * 70)

    model = NoSkipDenoiseNetMono(inchannels=1, outchannels=1, channels=16)
    total_params, trainable_params = count_parameters(model)
    model_size_kb = total_params * 4 / 1024
    size_str = f'{model_size_kb / 1024:.2f} MB' if model_size_kb >= 1024 else f'{model_size_kb:.2f} KB'

    print(f"  参数量:   {total_params:,d}")
    print(f"  可训练:   {trainable_params:,d}")
    print(f"  模型大小: {size_str} (float32)")

    input_shapes = {
        '256x256 (训练)': (1, 1, 256, 256),
        '1280x720 (推理)': (1, 1, 720, 1280),
    }

    print(f"\n  不同输入尺寸指标:")
    for shape_name, shape in input_shapes.items():
        flops_info = calculate_flops(model, input_shape=shape)
        if flops_info:
            print(f"    {shape_name}: FLOPs={flops_info['flops_str']}, MACs={flops_info['macs_str']}")
        x = torch.randn(*shape)
        with torch.no_grad():
            y = model(x)
        print(f"    输入: {x.shape} → 输出: {y.shape}")
        assert x.shape == y.shape, f"输入输出 shape 不一致: {x.shape} vs {y.shape}"

    print(f"\n  ✓ 所有测试通过")
    print("=" * 70)


if __name__ == "__main__":
    _self_test()
