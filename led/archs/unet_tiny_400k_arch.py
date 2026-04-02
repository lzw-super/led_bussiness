"""
超轻量化UNet架构 (UNetArch_tiny)
目标: 参数量约150k，适用于100x100输入

设计特点:
1. 基础通道数: 32
2. 下采样层数: 3层
3. 每层双卷积 (增强表达能力)
4. 使用深度可分离卷积 (减少参数)
5. 保留RepNR兼容性
"""

from led.utils.registry import ARCH_REGISTRY

import torch
from torch import nn
from torch.nn import functional as F
from led.utils.model_info import print_model_info

class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积模块: 深度卷积(逐通道) + 逐点卷积(1x1)

    相比普通卷积参数量:
    - 普通卷积: out_ch × in_ch × k²
    - 深度可分离: in_ch × k² + in_ch × out_ch

    参数量减少比例: 1/out_ch + 1/k²
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True):
        super().__init__()
        # 深度卷积: 每个输入通道单独卷积
        self.depthwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,  # 分组数=输入通道数
            bias=bias
        )
        # 逐点卷积: 1x1卷积调整通道数
        self.pointwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias
        )
        # 记录分组信息，供RepNR重参数化使用
        self.depthwise_groups = in_channels

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


@ARCH_REGISTRY.register()
class UNetArch_tiny_400k(nn.Module):
    """
    超轻量化UNet架构（4层版本）

    参数量: 约200k+
    输入尺寸: 任意能被16整除的尺寸（如96x96, 112x112等）

    结构:
    - 编码器: 4层下采样，每层2个DWS卷积（第1层用普通卷积）
    - 瓶颈层: 2个DWS卷积
    - 解码器: 4层上采样，每层2个DWS卷积（最后一层用普通卷积）
    - 输出层: 1x1普通卷积
    """
    def __init__(self, inchannels=4, outchannels=4, channels=16) -> None:
        super().__init__()

        # ==================== 编码器 (4层) ====================
        # Layer 1: inchannels → channels
        self.conv1_1 = nn.Conv2d(inchannels, channels, kernel_size=3, stride=1, padding=1)
        self.conv1_2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2)

        # Layer 2: channels → channels*2
        self.conv2_1 = DepthwiseSeparableConv(channels, channels * 2, kernel_size=3, stride=1, padding=1)
        self.conv2_2 = DepthwiseSeparableConv(channels * 2, channels * 2, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        # Layer 3: channels*2 → channels*4
        self.conv3_1 = DepthwiseSeparableConv(channels * 2, channels * 4, kernel_size=3, stride=1, padding=1)
        self.conv3_2 = DepthwiseSeparableConv(channels * 4, channels * 4, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2)

        # >>> 新增 Layer 4: channels*4 → channels*8 <<<
        self.conv4_1 = DepthwiseSeparableConv(channels * 4, channels * 8, kernel_size=3, stride=1, padding=1)
        self.conv4_2 = DepthwiseSeparableConv(channels * 8, channels * 8, kernel_size=3, stride=1, padding=1)
        self.pool4 = nn.MaxPool2d(kernel_size=2)

        # ==================== 瓶颈层 ====================
        self.bottleneck = DepthwiseSeparableConv(channels * 8, channels * 8, kernel_size=3, stride=1, padding=1)
        self.bottleneck_sub = DepthwiseSeparableConv(channels * 8, channels * 8, kernel_size=3, stride=1, padding=1)

        # ==================== 解码器 (4层) ====================
        # Up 4: channels*8 → channels*4
        self.up4 = nn.ConvTranspose2d(channels * 8, channels * 4, kernel_size=2, stride=2)
        # 拼接 conv4 (channels*8) → total: channels*4 + channels*8 = channels*12
        self.conv_up4_1 = DepthwiseSeparableConv(channels * 12, channels * 4, kernel_size=3, stride=1, padding=1)
        self.conv_up4_2 = DepthwiseSeparableConv(channels * 4, channels * 4, kernel_size=3, stride=1, padding=1)

        # Up 3: channels*4 → channels*2
        self.up3 = nn.ConvTranspose2d(channels * 4, channels * 2, kernel_size=2, stride=2)
        # 拼接 conv3 (channels*4) → total: channels*2 + channels*4 = channels*6
        self.conv_up3_1 = DepthwiseSeparableConv(channels * 6, channels * 2, kernel_size=3, stride=1, padding=1)
        self.conv_up3_2 = DepthwiseSeparableConv(channels * 2, channels * 2, kernel_size=3, stride=1, padding=1)

        # Up 2: channels*2 → channels
        self.up2 = nn.ConvTranspose2d(channels * 2, channels, kernel_size=2, stride=2)
        # 拼接 conv2 (channels*2) → total: channels + channels*2 = channels*3
        self.conv_up2_1 = DepthwiseSeparableConv(channels * 3, channels, kernel_size=3, stride=1, padding=1)
        self.conv_up2_2 = DepthwiseSeparableConv(channels, channels, kernel_size=3, stride=1, padding=1)

        # Up 1: channels → channels
        self.up1 = nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2)
        # 拼接 conv1 (channels) → total: channels + channels = channels*2
        self.conv_up1_1 = nn.Conv2d(channels * 2, channels, kernel_size=3, stride=1, padding=1)
        self.conv_up1_2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

        # ==================== 输出层 ====================
        self.conv_out = nn.Conv2d(channels, outchannels, kernel_size=1, stride=1)

    def _check_and_padding(self, x):
        """确保输入尺寸能被 2^4 = 16 整除"""
        _, _, h, w = x.size()
        stride = 16  # 2^4
        dh = (-h) % stride
        dw = (-w) % stride
        top_pad = dh // 2
        bottom_pad = dh - top_pad
        left_pad = dw // 2
        right_pad = dw - left_pad
        self.crop_indices = (left_pad, w + left_pad, top_pad, h + top_pad)
        return F.pad(x, (left_pad, right_pad, top_pad, bottom_pad), mode="reflect")

    def _check_and_crop(self, x):
        left, right, top, bottom = self.crop_indices
        return x[:, :, top:bottom, left:right]

    def lrelu(self, x):
        return torch.max(0.2 * x, x)

    def forward(self, x):
        x = self._check_and_padding(x)

        # ====== Encoder ======
        conv1 = self.lrelu(self.conv1_1(x))
        conv1 = self.lrelu(self.conv1_2(conv1))
        pool1 = self.pool1(conv1)

        conv2 = self.lrelu(self.conv2_1(pool1))
        conv2 = self.lrelu(self.conv2_2(conv2))
        pool2 = self.pool2(conv2)

        conv3 = self.lrelu(self.conv3_1(pool2))
        conv3 = self.lrelu(self.conv3_2(conv3))
        pool3 = self.pool3(conv3)

        # >>> 新增第4层 <<<
        conv4 = self.lrelu(self.conv4_1(pool3))
        conv4 = self.lrelu(self.conv4_2(conv4))
        pool4 = self.pool4(conv4)

        # ====== Bottleneck ======
        bn = self.lrelu(self.bottleneck(pool4))
        bn = self.lrelu(self.bottleneck_sub(bn))

        # ====== Decoder ======
        up4 = self.up4(bn)
        up4 = torch.cat([up4, conv4], dim=1)
        conv_up4 = self.lrelu(self.conv_up4_1(up4))
        conv_up4 = self.lrelu(self.conv_up4_2(conv_up4))

        up3 = self.up3(conv_up4)
        up3 = torch.cat([up3, conv3], dim=1)
        conv_up3 = self.lrelu(self.conv_up3_1(up3))
        conv_up3 = self.lrelu(self.conv_up3_2(conv_up3))

        up2 = self.up2(conv_up3)
        up2 = torch.cat([up2, conv2], dim=1)
        conv_up2 = self.lrelu(self.conv_up2_1(up2))
        conv_up2 = self.lrelu(self.conv_up2_2(conv_up2))

        up1 = self.up1(conv_up2)
        up1 = torch.cat([up1, conv1], dim=1)
        conv_up1 = self.lrelu(self.conv_up1_1(up1))
        conv_up1 = self.lrelu(self.conv_up1_2(conv_up1))

        out = self.conv_out(conv_up1)
        out = self._check_and_crop(out)
        return out

def count_parameters(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    # 测试模型
    model = UNetArch_tiny(inchannels=4, outchannels=4, channels=32)
    print_model_info(model, model_name='Denoising Network')
    # total, trainable = count_parameters(model)

    # print(f"UNetArch_tiny 参数统计:")
    # print(f"  总参数量: {total:,d}")
    # print(f"  可训练参数: {trainable:,d}")
    # print(f"  模型大小: {total * 4 / 1024 / 1024:.2f} MB (float32)")

    # 测试前向传播
    x = torch.randn(1, 4, 100, 100)
    y = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")