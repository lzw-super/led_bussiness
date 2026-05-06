"""
超轻量化UNet微型架构 (UNetArch_tiny_30k)
目标: 参数量约30k，输入82x80x8，输出82x80x4

设计特点:
1. 较小的通道数配置 (channels=10)
2. 保留完整的UNet结构
3. 混合使用普通卷积和深度可分离卷积
4. 适配82x80输入尺寸（自动padding对齐）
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
class UNetArch_tiny_30k(nn.Module):
    """
    超轻量化UNet微型架构 (参数量约26k)

    输入尺寸: 82x80x8 (HxWxC) → 自动padding到能被8整除的尺寸
    输出尺寸: 82x80x4 (裁剪恢复原始尺寸)

    设计策略:
    - 基础通道数: 10
    - 编码器: 3层，第1层使用普通卷积，其余使用DWS
    - 瓶颈层: 2个DWS卷积
    - 解码器: 3层，最后一层使用普通卷积，其余使用DWS
    """
    def __init__(self, inchannels=8, outchannels=4, channels=14) -> None:
        """
        Args:
            inchannels: 输入通道数 (默认8)
            outchannels: 输出通道数 (默认4)
            channels: 基础通道数 (默认14)
        """
        super().__init__()

        # ==================== 编码器 (Encoder) ====================
        # 第1层: inchannels → channels (使用普通卷积，保持特征质量)
        self.conv1_1 = nn.Conv2d(inchannels, channels, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2)  # 尺寸减半

        # 第2层: channels → channels*2 (使用DWS卷积)
        self.conv2_1 = DepthwiseSeparableConv(channels, channels * 2, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2)  # 尺寸减半

        # 第3层: channels*2 → channels*4 (使用DWS卷积)
        self.conv3_1 = DepthwiseSeparableConv(channels * 2, channels * 4, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2)  # 尺寸减半

        # ==================== 瓶颈层 (Bottleneck) ====================
        self.bottleneck_1 = DepthwiseSeparableConv(channels * 4, channels * 4, kernel_size=3, stride=1, padding=1)
        self.bottleneck_2 = DepthwiseSeparableConv(channels * 4, channels * 4, kernel_size=3, stride=1, padding=1)

        # ==================== 解码器 (Decoder) ====================
        # 上采样层3: channels*4 → channels*2
        self.up3 = nn.ConvTranspose2d(channels * 4, channels * 2, kernel_size=2, stride=2)
        # 拼接后: channels*2 + channels*4 = channels*6
        self.conv_up3 = DepthwiseSeparableConv(channels * 6, channels * 2, kernel_size=3, stride=1, padding=1)

        # 上采样层2: channels*2 → channels
        self.up2 = nn.ConvTranspose2d(channels * 2, channels, kernel_size=2, stride=2)
        # 拼接后: channels + channels*2 = channels*3
        self.conv_up2 = DepthwiseSeparableConv(channels * 3, channels, kernel_size=3, stride=1, padding=1)

        # 上采样层1: channels → channels (使用普通卷积保持输出质量)
        self.up1 = nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2)
        # 拼接后: channels + channels = channels*2
        self.conv_up1 = nn.Conv2d(channels * 2, channels, kernel_size=3, stride=1, padding=1)

        # ==================== 输出层 ====================
        self.conv_out = nn.Conv2d(channels, outchannels, kernel_size=1, stride=1)

    def _check_and_padding(self, x):
        """
        预处理: 对输入图像填充，确保尺寸能被下采样步长整除

        对于3层下采样，步长 = 2^3 = 8
        输入82x80:
        - 82 % 8 = 2 → 需要填充
        - 80 % 8 = 0 → 不需要填充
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
            x: 输入张量 [B, 8, H, W] (如 [B, 8, 82, 80])
        Returns:
            out: 输出张量 [B, 4, H, W] (如 [B, 4, 82, 80])
        """
        # 预处理: 填充
        x = self._check_and_padding(x)

        # ==================== 编码器 ====================
        # 第1层
        conv1 = self.lrelu(self.conv1_1(x))
        pool1 = self.pool1(conv1)

        # 第2层
        conv2 = self.lrelu(self.conv2_1(pool1))
        pool2 = self.pool2(conv2)

        # 第3层
        conv3 = self.lrelu(self.conv3_1(pool2))
        pool3 = self.pool3(conv3)

        # ==================== 瓶颈层 ====================
        bn = self.lrelu(self.bottleneck_1(pool3))
        bn = self.lrelu(self.bottleneck_2(bn))

        # ==================== 解码器 ====================
        # 上采样层3
        up3 = self.up3(bn)
        up3 = torch.cat([up3, conv3], dim=1)
        conv_up3 = self.lrelu(self.conv_up3(up3))

        # 上采样层2
        up2 = self.up2(conv_up3)
        up2 = torch.cat([up2, conv2], dim=1)
        conv_up2 = self.lrelu(self.conv_up2(up2))

        # 上采样层1
        up1 = self.up1(conv_up2)
        up1 = torch.cat([up1, conv1], dim=1)
        conv_up1 = self.lrelu(self.conv_up1(up1))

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
    print("=" * 70)
    print("测试 UNetArch_tiny_30k (超轻量化模型)")
    print("=" * 70)

    model = UNetArch_tiny_30k(inchannels=8, outchannels=4, channels=14)
    print_model_info(model, model_name='UNetArch_tiny_30k', input_shape=(1, 8, 82, 80))

    # 测试前向传播
    x = torch.randn(1, 8, 82, 80)
    y = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")

    # 详细参数统计
    print("\n" + "=" * 70)
    print("详细参数统计")
    print("=" * 70)
    total_params = 0
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        print(f"{name}: {param_count:,d} 参数")

    print(f"\n总参数量: {total_params:,d} ({total_params/1e3:.2f}k)")
    print(f"目标参数量: < 30k")
    print(f"达标状态: {'✓ 达标' if total_params < 30000 else '✗ 超标'}")