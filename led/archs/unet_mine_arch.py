# 从注册表导入ARCH_REGISTRY，用于注册网络架构（框架级别的模块管理）
from led.utils.registry import ARCH_REGISTRY

# 导入PyTorch核心库
import torch
from torch import nn
from torch.nn import functional as F


# 注册该网络架构，使框架能通过"UNetArch"名称调用该类
@ARCH_REGISTRY.register()
class UNetArch_mine(nn.Module):
    """
    轻量化UNet架构（基于CVPR 2018 "Learning to see in the dark" 改进）
    轻量化改动：
    1. 基础通道数从32→16；
    2. 删减最深处的conv5/upv6层（从5层下采样→4层）；
    3. 调整所有层的通道数倍数，最大仅到×8（原×16）；
    """
    def __init__(self, inchannels=3, outchannels=3, channels=16) -> None:
        """
        初始化UNet网络
        Args:
            inchannels: 输入通道数（默认3，实际用4对应RAW图RGGB）
            outchannels: 输出通道数（默认3，实际用4）
            channels: 基础通道数（轻量化后设为16）
        """
        super().__init__()

        # -------------------------- 下采样阶段（Encoder）--------------------------
        # 第1层下采样：输入→基础通道数（16）
        self.conv1_1 = nn.Conv2d(inchannels, channels, kernel_size=3, stride=1, padding=1)  # 3×3卷积，保持尺寸不变
        self.conv1_2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)    # 二次卷积增强特征
        self.pool1 = nn.MaxPool2d(kernel_size=2)  # 最大池化，尺寸减半（H/W→1/2）

        # 第2层下采样：16→32（channels×2）
        self.conv2_1 = nn.Conv2d(channels, channels * 2, kernel_size=3, stride=1, padding=1)
        self.conv2_2 = nn.Conv2d(channels * 2, channels * 2, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2)  # 尺寸再次减半（H/W→1/4）

        # 第3层下采样：32→64（channels×4）
        self.conv3_1 = nn.Conv2d(channels * 2, channels * 4, kernel_size=3, stride=1, padding=1)
        self.conv3_2 = nn.Conv2d(channels * 4, channels * 4, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2)  # 尺寸减半（H/W→1/8）

        # 第4层下采样：64→128（channels×8）【轻量化：删减原第5层（×16）】
        self.conv4_1 = nn.Conv2d(channels * 4, channels * 8, kernel_size=3, stride=1, padding=1)
        self.conv4_2 = nn.Conv2d(channels * 8, channels * 8, kernel_size=3, stride=1, padding=1)
        self.pool4 = nn.MaxPool2d(kernel_size=2)  # 尺寸减半（H/W→1/16）

        # -------------------------- 上采样阶段（Decoder）--------------------------
        # 第1层上采样：128→64（对应第4层下采样的逆操作）【轻量化：删减原upv6（对应conv5）】
        self.upv7 = nn.ConvTranspose2d(channels * 8, channels * 4, 2, stride=2)  # 转置卷积，尺寸翻倍（H/W→1/8）
        # 注意：conv7_1 输入来自 upv7(64通道) + conv4(128通道) 的拼接 = 192通道
        self.conv7_1 = nn.Conv2d(channels * 8 + channels * 4, channels * 4, kernel_size=3, stride=1, padding=1)  # 拼接后卷积（64+128=192→64）
        self.conv7_2 = nn.Conv2d(channels * 4, channels * 4, kernel_size=3, stride=1, padding=1)    # 二次卷积

        # 第2层上采样：64→32（对应第3层下采样的逆操作）
        self.upv8 = nn.ConvTranspose2d(channels * 4, channels * 2, 2, stride=2)  # 尺寸翻倍（H/W→1/4）
        # 注意：conv8_1 输入来自 upv8(32通道) + conv3(64通道) 的拼接 = 96通道
        self.conv8_1 = nn.Conv2d(channels * 4 + channels * 2, channels * 2, kernel_size=3, stride=1, padding=1)  # 拼接后卷积（32+64=96→32）
        self.conv8_2 = nn.Conv2d(channels * 2, channels * 2, kernel_size=3, stride=1, padding=1)    # 二次卷积

        # 第3层上采样：32→16（对应第2层下采样的逆操作）
        self.upv9 = nn.ConvTranspose2d(channels * 2, channels, 2, stride=2)  # 尺寸翻倍（H/W→1/2）
        # 注意：conv9_1 输入来自 upv9(16通道) + conv2(32通道) 的拼接 = 48通道
        self.conv9_1 = nn.Conv2d(channels + channels * 2, channels, kernel_size=3, stride=1, padding=1)  # 拼接后卷积（16+32=48→16）
        self.conv9_2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)        # 二次卷积

        # 第4层上采样：16→16（对应第1层下采样的逆操作，恢复原始尺寸）
        self.upv10 = nn.ConvTranspose2d(channels, channels, 2, stride=2)  # 尺寸翻倍（H/W→原始尺寸）
        # 注意：conv10_1 输入来自 upv10(16通道) + conv1(16通道) 的拼接 = 32通道
        self.conv10_1 = nn.Conv2d(channels + channels, channels, kernel_size=3, stride=1, padding=1)  # 拼接后卷积（16+16=32→16）
        self.conv10_2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)        # 二次卷积

        # 输出层：16→输出通道数（4），1×1卷积调整通道数（无尺寸变化）
        self.conv11_1 = nn.Conv2d(channels, outchannels, kernel_size=1, stride=1)

    def _check_and_padding(self, x):
        """
        预处理：对输入图像填充，确保尺寸能被下采样/上采样的步长整除（避免尺寸不匹配）
        Args:
            x: 输入张量 (B, C, H, W)
        Returns:
            padded_tensor: 填充后的张量
        """
        # 获取输入尺寸
        _, _, h, w = x.size()
        # 计算所需的步长（轻量化后下采样4次，步长=2^(4)=16）
        stride = (2 ** (4))

        # 计算需要填充的像素数（使H/W能被stride整除）
        dh = -h % stride  # 高度方向需要填充的总像素
        dw = -w % stride  # 宽度方向需要填充的总像素

        # 均分填充到上下/左右（保证中心对齐）
        top_pad = dh // 2
        bottom_pad = dh - top_pad
        left_pad = dw // 2
        right_pad = dw - left_pad
        # 记录裁剪索引（后续恢复原尺寸）
        self.crop_indices = (left_pad, w+left_pad, top_pad, h+top_pad)

        # 反射填充（避免边缘失真）
        padded_tensor = F.pad(
            x, (left_pad, right_pad, top_pad, bottom_pad), mode="reflect"
        )

        return padded_tensor

    def _check_and_crop(self, x):
        """
        后处理：裁剪填充的部分，恢复输入图像的原始尺寸
        Args:
            x: 上采样后的输出张量
        Returns:
            croped_x: 裁剪后的张量（与输入尺寸一致）
        """
        left, right, top, bottom = self.crop_indices
        x = x[:, :, top:bottom, left:right]  # 按记录的索引裁剪
        return x

    def lrelu(self, x):
        """
        自定义LeakyReLU激活函数（负斜率0.2）
        Args:
            x: 卷积输出张量
        Returns:
            激活后的张量
        """
        outt = torch.max(0.2 * x, x)  # max(负斜率×x, x)，保留负区间的微弱梯度
        return outt

    def forward(self, x):
        """
        前向传播：下采样→上采样→输出
        Args:
            x: 输入张量 (B, 4, H, W)（RAW图像）
        Returns:
            out: 输出张量 (B, 4, H, W)（修复后的RAW图像）
        """
        # 1. 预处理：填充输入图像
        x = self._check_and_padding(x)

        # 2. 下采样（Encoder）
        # 第1层下采样
        conv1 = self.lrelu(self.conv1_1(x))    # 卷积+激活
        conv1 = self.lrelu(self.conv1_2(conv1))# 二次卷积+激活
        pool1 = self.pool1(conv1)              # 池化

        # 第2层下采样
        conv2 = self.lrelu(self.conv2_1(pool1))
        conv2 = self.lrelu(self.conv2_2(conv2))
        pool2 = self.pool1(conv2)  # 复用pool1（MaxPool2d参数一致）

        # 第3层下采样
        conv3 = self.lrelu(self.conv3_1(pool2))
        conv3 = self.lrelu(self.conv3_2(conv3))
        pool3 = self.pool1(conv3)

        # 第4层下采样（轻量化：删减原第5层）
        conv4 = self.lrelu(self.conv4_1(pool3))
        conv4 = self.lrelu(self.conv4_2(conv4))
        pool4 = self.pool1(conv4)

        # 3. 上采样（Decoder）【轻量化：删减原upv6/conv6】
        # 第1层上采样（对应第4层下采样）
        up7 = self.upv7(pool4)                # 转置卷积上采样
        up7 = torch.cat([up7, conv4], 1)      # 拼接跳连特征（保留浅层细节）
        conv7 = self.lrelu(self.conv7_1(up7)) # 卷积融合特征
        conv7 = self.lrelu(self.conv7_2(conv7))

        # 第2层上采样（对应第3层下采样）
        up8 = self.upv8(conv7)
        up8 = torch.cat([up8, conv3], 1)
        conv8 = self.lrelu(self.conv8_1(up8))
        conv8 = self.lrelu(self.conv8_2(conv8))

        # 第3层上采样（对应第2层下采样）
        # 注意：轻量化版本只有4层下采样，所以这里对应 conv2，不是 conv1
        up9 = self.upv9(conv8)
        up9 = torch.cat([up9, conv2], 1)  # 拼接第2层下采样的conv2特征（尺寸匹配）
        conv9 = self.lrelu(self.conv9_1(up9))
        conv9 = self.lrelu(self.conv9_2(conv9))

        # 第4层上采样（对应第1层下采样，恢复原始尺寸）
        up10 = self.upv10(conv9)
        up10 = torch.cat([up10, conv1], 1)  # 拼接第1层下采样的conv1特征
        conv10 = self.lrelu(self.conv10_1(up10))
        conv10 = self.lrelu(self.conv10_2(conv10))

        # 4. 输出层：1×1卷积调整通道数
        conv11 = self.conv11_1(conv10)
        # 5. 后处理：裁剪回原始尺寸
        out = self._check_and_crop(conv11)
        return out