"""
轻量级去噪网络架构 (TinyDenoiseNet)
参数量目标: <200k, FLOPs目标: <200M (输入1x4x128x128)

设计思路:
- 结合NAFNet的NAFBlock和UNet的编解码器结构
- 3层编解码器 + 中间块
- 初始通道数12, 使用深度可分离卷积减少参数
- SimpleGate替代激活函数, SCA通道注意力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from led.utils.registry import ARCH_REGISTRY


class LayerNorm2d(nn.Module):
    """轻量级LayerNorm2d"""
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        # 计算均值和方差
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        # 归一化
        x = (x - mean) / (var + self.eps).sqrt()
        # 应用权重和偏置
        x = self.weight.view(1, -1, 1, 1) * x + self.bias.view(1, -1, 1, 1)
        return x


class SimpleGate(nn.Module):
    """SimpleGate: 将特征分成两部分相乘，替代激活函数"""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class TinyNAFBlock(nn.Module):
    """
    轻量级NAFBlock
    - DW_Expand=1 (减少扩张比例)
    - FFN_Expand=1 (减少扩张比例)
    - 使用深度可分离卷积
    """
    def __init__(self, c, DW_Expand=1, FFN_Expand=1, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * DW_Expand

        # 第一个1x1卷积: 扩展通道
        self.conv1 = nn.Conv2d(c, dw_channel * 2, kernel_size=1, bias=True)
        # 深度可分离卷积
        self.dwconv = nn.Conv2d(dw_channel * 2, dw_channel * 2, kernel_size=3,
                                padding=1, groups=dw_channel * 2, bias=True)
        # SimpleGate会将通道减半
        # 简化的通道注意力 (SCA)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel, dw_channel, kernel_size=1, bias=True)
        )
        # 第三个1x1卷积: 恢复通道
        self.conv3 = nn.Conv2d(dw_channel, c, kernel_size=1, bias=True)

        # FFN部分
        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel * 2, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel, c, kernel_size=1, bias=True)

        # 归一化层
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        # Dropout
        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        # 可学习的残差缩放参数
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp

        # 第一部分: 类似注意力的处理
        x = self.norm1(x)
        x = self.conv1(x)
        x = self.dwconv(x)
        x = self.simple_gate(x)  # SimpleGate通道减半
        x = x * self.sca(x)      # 通道注意力
        x = self.conv3(x)
        x = self.dropout1(x)
        y = inp + x * self.beta

        # 第二部分: FFN
        x = self.norm2(y)
        x = self.conv4(x)
        x = self.simple_gate(x)
        x = self.conv5(x)
        x = self.dropout2(x)

        return y + x * self.gamma

    def simple_gate(self, x):
        """SimpleGate实现"""
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class DownSample(nn.Module):
    """下采样: 使用步长为2的卷积"""
    def __init__(self, chan):
        super().__init__()
        self.conv = nn.Conv2d(chan, chan * 2, kernel_size=3, stride=2, padding=1, bias=True)

    def forward(self, x):
        return self.conv(x)


class UpSample(nn.Module):
    """上采样: PixelShuffle"""
    def __init__(self, chan):
        super().__init__()
        self.conv = nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x):
        return self.ps(self.conv(x))


@ARCH_REGISTRY.register()
class TinyDenoiseNet(nn.Module):
    """
    轻量级去噪网络

    Args:
        img_channel: 输入通道数 (默认4, RAW图像的Bayer模式)
        width: 初始通道宽度 (默认12)
        middle_blk_num: 中间块数量 (默认1)
        enc_blk_nums: 各编码器层的块数量列表
        dec_blk_nums: 各解码器层的块数量列表
    """
    def __init__(self, img_channel=4, width=12, middle_blk_num=1,
                 enc_blk_nums=[1, 1, 1], dec_blk_nums=[1, 1, 1]):
        super().__init__()

        # 输入卷积
        self.intro = nn.Conv2d(img_channel, width, kernel_size=3, padding=1, bias=True)
        # 输出卷积
        self.ending = nn.Conv2d(width, img_channel, kernel_size=3, padding=1, bias=True)

        # 编码器、解码器、中间块、上采样、下采样
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        chan = width
        # 构建编码器
        for num in enc_blk_nums:
            self.encoders.append(
                nn.Sequential(*[TinyNAFBlock(chan) for _ in range(num)])
            )
            self.downs.append(DownSample(chan))
            chan = chan * 2

        # 中间块
        self.middle_blks = nn.Sequential(
            *[TinyNAFBlock(chan) for _ in range(middle_blk_num)]
        )

        # 构建解码器
        for num in dec_blk_nums:
            self.ups.append(UpSample(chan))
            chan = chan // 2
            self.decoders.append(
                nn.Sequential(*[TinyNAFBlock(chan) for _ in range(num)])
            )

        # 计算padding大小
        self.padder_size = 2 ** len(self.encoders)

    def forward(self, inp):
        _, _, H, W = inp.shape
        inp = self.check_image_size(inp)

        x = self.intro(inp)

        encs = []
        # 编码路径
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)

        # 中间处理
        x = self.middle_blks(x)

        # 解码路径
        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip  # Skip connection
            x = decoder(x)

        x = self.ending(x)
        x = x + inp  # 全局残差

        return x[:, :, :H, :W]

    def check_image_size(self, x):
        """检查并调整图像大小以适应下采样"""
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
        return x


# 测试代码
if __name__ == '__main__':
    import torch
    from led.utils.model_info import print_model_info

    # 创建模型
    model = TinyDenoiseNet(img_channel=4, width=12, middle_blk_num=1,
                           enc_blk_nums=[1, 1, 1], dec_blk_nums=[1, 1, 1])

    # 打印模型信息
    print_model_info(model, model_name='TinyDenoiseNet', input_shape=(1, 4, 128, 128))

    # 测试前向传播
    x = torch.randn(1, 4, 128, 128)
    y = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")