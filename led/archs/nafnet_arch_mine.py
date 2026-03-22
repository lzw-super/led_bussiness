import torch
import torch.nn as nn
import torch.nn.functional as F
from led.utils.registry import ARCH_REGISTRY

# 自定义LayerNorm2d（适配2D特征图，比原生LayerNorm更适合图像任务）
class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        """
        前向传播：计算2D特征图的LayerNorm
        Args:
            ctx: 上下文，保存反向传播需要的变量
            x: 输入特征图 [N, C, H, W]
            weight: 通道权重 [C]
            bias: 通道偏置 [C]
            eps: 防止除零的小值
        """
        ctx.eps = eps
        N, C, H, W = x.size()
        # 按通道维度计算均值和方差
        mu = x.mean(1, keepdim=True)  # [N,1,H,W]
        var = (x - mu).pow(2).mean(1, keepdim=True)  # [N,1,H,W]
        # 标准化
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        # 应用权重和偏置
        y = weight.view(1, C, 1, 1) * y + bias.view(1, C, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        """反向传播：计算梯度并返回"""
        eps = ctx.eps
        N, C, H, W = grad_output.size()
        y, var, weight = ctx.saved_variables
        # 梯度计算（适配2D特征的链式法则）
        g = grad_output * weight.view(1, C, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)
        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1. / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return gx, (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0), grad_output.sum(dim=3).sum(dim=2).sum(dim=0), None

class LayerNorm2d(nn.Module):
    """适配图像任务的2D LayerNorm（按通道归一化）"""
    def __init__(self, channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.weight = nn.Parameter(torch.ones(channels))  # 通道权重
        self.bias = nn.Parameter(torch.zeros(channels))    # 通道偏置
        self.eps = eps  # 数值稳定性参数

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)

class SimpleGate(nn.Module):
    """简单门控机制：将通道分两半相乘，降低计算量同时增强特征交互"""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)  # 通道维度切分为两半 [N,C/2,H,W]
        return x1 * x2  # 逐元素相乘，实现门控

class NAFBlock(nn.Module):
    """NAFNet的核心模块：轻量化特征增强块
    改进点：将扩张系数改为可配置，默认值从2→1.5（轻量化）
    """
    def __init__(self, c, DW_Expand=1.5, FFN_Expand=1.5, drop_out_rate=0.):
        super().__init__()
        # 深度卷积通道数（扩张系数从2→1.5，减少计算量）
        dw_channel = int(c * DW_Expand)
        # 1x1卷积：升维（通道数从c→dw_channel）
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        # 深度卷积：3x3分组卷积（groups=dw_channel），仅空间卷积，不改变通道数
        self.dwconv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1,
                               groups=dw_channel, bias=True)
        # 1x1卷积：降维（通道数从dw_channel/2→c）
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        # 简化通道注意力（SCA）：全局平均池化+1x1卷积，无激活函数，轻量化
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化 [N,C,H,W]→[N,C,1,1]
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )

        # 简单门控（替代复杂的注意力机制）
        self.sg = SimpleGate()

        # FFN前馈网络通道数（扩张系数从2→1.5）
        ffn_channel = int(c * FFN_Expand)
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        # 归一化层（适配2D特征）
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        # Dropout（默认关闭，轻量化）
        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        # 可学习的缩放系数（替代残差连接的固定权重）
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        """
        NAFBlock前向传播：残差+门控+注意力的轻量化组合
        Args:
            inp: 输入特征 [N,C,H,W]
        Returns:
            增强后的特征 [N,C,H,W]
        """
        # 第一分支：深度卷积+门控+通道注意力
        x = inp
        x = self.norm1(x)                # 归一化
        x = self.conv1(x)                # 升维
        x = self.dwconv2(x)              # 空间特征提取
        x = self.sg(x)                   # 门控筛选
        x = x * self.sca(x)              # 通道注意力加权
        x = self.conv3(x)                # 降维
        x = self.dropout1(x)             # 正则化
        y = inp + x * self.beta          # 残差连接（带可学习系数）

        # 第二分支：前馈网络（FFN）
        x = self.conv4(self.norm2(y))    # 升维
        x = self.sg(x)                   # 门控筛选
        x = self.conv5(x)                # 降维
        x = self.dropout2(x)             # 正则化

        # 最终残差连接（带可学习系数）
        return y + x * self.gamma

class DownSample(nn.Module):
    """下采样模块：2x2卷积步长2，通道数翻倍（轻量化，无池化）"""
    def __init__(self, chan) -> None:
        super().__init__()
        self.downconv = nn.Conv2d(chan, 2*chan, 2, 2)  # 2x2卷积，步长2，通道数×2

    def forward(self, x):
        return self.downconv(x)

class UpSample(nn.Module):
    """上采样模块：PixelShuffle（亚像素卷积），通道数先翻倍再洗牌，无反卷积（轻量化）"""
    def __init__(self, chan) -> None:
        super().__init__()
        self.upconv = nn.Conv2d(chan, chan * 2, 1, bias=False)  # 1x1卷积升维（通道数×2）
        self.pixel_shuffle = nn.PixelShuffle(2)  # 亚像素洗牌，分辨率×2，通道数÷2

    def forward(self, x):
        return self.pixel_shuffle(self.upconv(x))

@ARCH_REGISTRY.register()  # 注册到网络注册表，供配置文件调用
class NAFNet(nn.Module):
    """
    NAFNet主网络：编码器-解码器结构，轻量化图像恢复网络
    适配RAW图像去噪（4通道），核心轻量化设计：
    1. 无池化/反卷积，用卷积步长和PixelShuffle实现上下采样
    2. 用SimpleGate替代复杂注意力，降低计算量
    3. 用LayerNorm2d替代BN，适配小批量训练
    """
    def __init__(self, img_channel=3, width=16, middle_blk_num=1, enc_blk_nums=[], dec_blk_nums=[]):
        super().__init__()

        # 输入层：将输入通道（4）映射到基础通道数（width）
        self.intro = nn.Conv2d(in_channels=img_channel, out_channels=width, kernel_size=3,
                              padding=1, stride=1, groups=1, bias=True)
        # 输出层：将基础通道数映射回输入通道（4），实现去噪输出
        self.ending = nn.Conv2d(in_channels=width, out_channels=img_channel, kernel_size=3,
                              padding=1, stride=1, groups=1, bias=True)

        # 编码器/解码器/中间层/上下采样模块初始化
        self.encoders = nn.ModuleList()  # 编码器：多阶段特征提取，分辨率递减，通道数递增
        self.decoders = nn.ModuleList()  # 解码器：多阶段特征恢复，分辨率递增，通道数递减
        self.middle_blks = nn.ModuleList()  # 中间瓶颈层：编码器和解码器之间的特征融合
        self.ups = nn.ModuleList()       # 上采样模块（解码器用）
        self.downs = nn.ModuleList()     # 下采样模块（编码器用）

        chan = width  # 当前通道数，初始为基础通道数
        # 构建编码器：每个阶段包含NAFBlock+下采样
        for num in enc_blk_nums:
            # 编码器阶段：num个NAFBlock堆叠
            self.encoders.append(
                nn.Sequential(*[NAFBlock(chan) for _ in range(num)])
            )
            # 下采样：通道数×2，分辨率÷2
            self.downs.append(DownSample(chan))
            chan = chan * 2  # 更新通道数

        # 构建中间瓶颈层：middle_blk_num个NAFBlock堆叠
        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])

        # 构建解码器：每个阶段包含上采样+NAFBlock（和编码器对称）
        for num in dec_blk_nums:
            # 上采样：通道数÷2，分辨率×2
            self.ups.append(UpSample(chan))
            chan = chan // 2  # 更新通道数
            # 解码器阶段：num个NAFBlock堆叠（融合编码器的残差特征）
            self.decoders.append(
                nn.Sequential(*[NAFBlock(chan) for _ in range(num)])
            )

        # 图像尺寸补齐系数：保证分辨率是2^编码器阶段数的倍数（避免上下采样尺寸不匹配）
        self.padder_size = 2 ** len(self.encoders)

    def check_image_size(self, x):
        """补齐图像尺寸到padder_size的倍数，避免上下采样后尺寸不一致"""
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))  # 右/下补齐
        return x

    def forward(self, inp):
        """
        NAFNet前向传播：编码器→中间层→解码器→残差输出
        Args:
            inp: 输入噪声图像 [N,4,H,W]（RAW格式）
        Returns:
            去噪后的图像 [N,4,H,W]
        """
        B, C, H, W = inp.shape
        inp = self.check_image_size(inp)  # 补齐尺寸

        # 输入层映射
        x = self.intro(inp)

        # 编码器前向：保存各阶段特征（用于解码器残差连接）
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)  # 编码器特征提取
            encs.append(x)  # 保存残差特征
            x = down(x)     # 下采样

        # 中间瓶颈层特征融合
        x = self.middle_blks(x)

        # 解码器前向：融合编码器残差特征
        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)               # 上采样恢复分辨率
            x = x + enc_skip        # 残差融合编码器特征
            x = decoder(x)          # 解码器特征恢复

        # 输出层映射+残差连接（保留输入的原始信息，增强稳定性）
        x = self.ending(x)
        x = x + inp

        # 裁剪回原始尺寸（去掉补齐的部分）
        return x[:, :, :H, :W]