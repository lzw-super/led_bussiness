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
class UNetArch_tiny(nn.Module):
    """
    超轻量化UNet架构

    参数量: 约128k (不含RepNR额外参数)
    输入尺寸: 100x100 (或任意能被8整除的尺寸)

    结构:
    - 编码器: 3层下采样，每层2个DWS卷积
    - 瓶颈层: 1个DWS卷积
    - 解码器: 3层上采样，每层2个DWS卷积
    - 输出层: 1x1普通卷积 (不转换RepNR)
    """
    def __init__(self, inchannels=4, outchannels=4, channels=16) -> None:
        """
        Args:
            inchannels: 输入通道数 (默认4，对应RAW图RGGB)
            outchannels: 输出通道数 (默认4)
            channels: 基础通道数 (默认32)
        """
        super().__init__()

        # ==================== 编码器 (Encoder) ====================
        # 第1层: inchannels → channels
        self.conv1_1 = nn.Conv2d(inchannels, channels, kernel_size=3, stride=1, padding=1)
        self.conv1_2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2)  # 尺寸减半

        # 第2层: channels → channels*2
        self.conv2_1 = DepthwiseSeparableConv(channels, channels * 2, kernel_size=3, stride=1, padding=1)
        self.conv2_2 = DepthwiseSeparableConv(channels * 2, channels * 2, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2)  # 尺寸减半

        # 第3层: channels*2 → channels*4
        self.conv3_1 = DepthwiseSeparableConv(channels * 2, channels * 4, kernel_size=3, stride=1, padding=1)
        self.conv3_2 = DepthwiseSeparableConv(channels * 4, channels * 4, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2)  # 尺寸减半

        # ==================== 瓶颈层 (Bottleneck) ====================
        self.bottleneck = DepthwiseSeparableConv(channels * 4, channels * 4, kernel_size=3, stride=1, padding=1)
        self.bottleneck_sub = DepthwiseSeparableConv(channels * 4, channels * 4, kernel_size=3, stride=1, padding=1) #16通道添加则200k

        # ==================== 解码器 (Decoder) ====================
        # 上采样层3: channels*4 → channels*2
        self.up3 = nn.ConvTranspose2d(channels * 4, channels * 2, kernel_size=2, stride=2)
        # 拼接后: channels*2 + channels*4 = channels*6
        self.conv_up3_1 = DepthwiseSeparableConv(channels * 6, channels * 2, kernel_size=3, stride=1, padding=1)
        self.conv_up3_2 = DepthwiseSeparableConv(channels * 2, channels * 2, kernel_size=3, stride=1, padding=1)

        # 上采样层2: channels*2 → channels
        self.up2 = nn.ConvTranspose2d(channels * 2, channels, kernel_size=2, stride=2)
        # 拼接后: channels + channels*2 = channels*3
        self.conv_up2_1 = DepthwiseSeparableConv(channels * 3, channels, kernel_size=3, stride=1, padding=1)
        self.conv_up2_2 = DepthwiseSeparableConv(channels, channels, kernel_size=3, stride=1, padding=1)

        # 上采样层1: channels → channels
        self.up1 = nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2)
        # 拼接后: channels + channels = channels*2
        self.conv_up1_1 = nn.Conv2d(channels * 2, channels, kernel_size=3, stride=1, padding=1)
        self.conv_up1_2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

        # ==================== 输出层 ====================
        # 使用普通卷积，不转换RepNR
        self.conv_out = nn.Conv2d(channels, outchannels, kernel_size=1, stride=1)

    def _check_and_padding(self, x):
        """
        预处理: 对输入图像填充，确保尺寸能被下采样步长整除

        对于3层下采样，步长 = 2^3 = 8
        输入100x100 → 100 % 8 = 4，需要填充
        """
        _, _, h, w = x.size()
        stride = 8  # 2^3 = 8

        dh = -h % stride
        dw = -w % stride

        top_pad = dh // 2
        bottom_pad = dh - top_pad
        left_pad = dw // 2
        right_pad = dw - left_pad

        self.crop_indices = (left_pad, w + left_pad, top_pad, h + top_pad)

        padded_tensor = F.pad(
            x, (left_pad, right_pad, top_pad, bottom_pad), mode="reflect"
        )

        return padded_tensor

    def _check_and_crop(self, x):
        """后处理: 裁剪填充的部分，恢复输入图像的原始尺寸"""
        left, right, top, bottom = self.crop_indices
        x = x[:, :, top:bottom, left:right]
        return x

    def lrelu(self, x):
        """LeakyReLU激活函数 (负斜率0.2)"""
        return torch.max(0.2 * x, x)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入张量 [B, 4, H, W]
        Returns:
            out: 输出张量 [B, 4, H, W]
        """
        # 预处理: 填充
        x = self._check_and_padding(x)

        # ==================== 编码器 ====================
        # 第1层
        conv1 = self.lrelu(self.conv1_1(x))
        conv1 = self.lrelu(self.conv1_2(conv1))
        pool1 = self.pool1(conv1)

        # 第2层
        conv2 = self.lrelu(self.conv2_1(pool1))
        conv2 = self.lrelu(self.conv2_2(conv2))
        pool2 = self.pool2(conv2)

        # 第3层
        conv3 = self.lrelu(self.conv3_1(pool2))
        conv3 = self.lrelu(self.conv3_2(conv3))
        pool3 = self.pool3(conv3)

        # ==================== 瓶颈层 ====================
        bn = self.lrelu(self.bottleneck(pool3))
        bn = self.lrelu(self.bottleneck_sub(bn))

        # ==================== 解码器 ====================
        # 上采样层3
        up3 = self.up3(bn)
        up3 = torch.cat([up3, conv3], dim=1)
        conv_up3 = self.lrelu(self.conv_up3_1(up3))
        conv_up3 = self.lrelu(self.conv_up3_2(conv_up3))

        # 上采样层2
        up2 = self.up2(conv_up3)
        up2 = torch.cat([up2, conv2], dim=1)
        conv_up2 = self.lrelu(self.conv_up2_1(up2))
        conv_up2 = self.lrelu(self.conv_up2_2(conv_up2))

        # 上采样层1
        up1 = self.up1(conv_up2)
        up1 = torch.cat([up1, conv1], dim=1)
        conv_up1 = self.lrelu(self.conv_up1_1(up1))
        conv_up1 = self.lrelu(self.conv_up1_2(conv_up1))

        # ==================== 输出层 ====================
        out = self.conv_out(conv_up1)

        # 后处理: 裁剪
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