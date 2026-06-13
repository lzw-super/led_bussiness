"""蒸馏专用的边缘 + 结构感知组合损失.

设计目标:
    在不改 DistillationModel 训练流程的前提下, 提供单一 distill_opt 即可
    覆盖 "输出 + 边缘 (Sobel) + 边缘 (Laplacian) + 结构 (SSIM)" 四种监督信号,
    用于 RAW 4 通道 (RGGB) 蒸馏场景.

输入约定:
    student_output / teacher_output 均为 (N, 4, H, W) 的归一化 RAW
    (像素值已是 [0, 1] 区间). 损失逐通道独立计算后取平均.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from led.utils.registry import LOSS_REGISTRY


# ============================================================================
# 边缘算子 (Sobel / Laplacian) — 以 depthwise conv 形式实现, 各通道独立
# ============================================================================

def _build_sobel_kernels(num_channels: int, device=None, dtype=None) -> tuple[torch.Tensor, torch.Tensor]:
    """构造 (num_channels, 1, 3, 3) 的 Sobel x / y 卷积核 (depthwise)."""
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=device, dtype=dtype,
    )
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=device, dtype=dtype,
    )
    kx = kx.view(1, 1, 3, 3).expand(num_channels, 1, 3, 3).contiguous()
    ky = ky.view(1, 1, 3, 3).expand(num_channels, 1, 3, 3).contiguous()
    return kx, ky


def _build_laplacian_kernel(num_channels: int, device=None, dtype=None) -> torch.Tensor:
    """构造 (num_channels, 1, 3, 3) 的 4-邻域 Laplacian depthwise 卷积核."""
    k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=device, dtype=dtype,
    )
    return k.view(1, 1, 3, 3).expand(num_channels, 1, 3, 3).contiguous()


def _depthwise_conv(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """对 (N, C, H, W) 做 depthwise 3x3 卷积, replicate padding 避免边界伪影."""
    x_padded = F.pad(x, (1, 1, 1, 1), mode='replicate')
    return F.conv2d(x_padded, kernel, groups=x.shape[1])


@LOSS_REGISTRY.register()
class SobelLoss(nn.Module):
    """Sobel 边缘 L1 损失: |Sobel(pred) - Sobel(target)|.

    pred / target 期望为 (N, C, H, W). 对 x / y 两个方向分别计算 L1, 再取平均.
    """

    def __init__(self, loss_weight: float = 1.0, num_channels: int = 4):
        super().__init__()
        self.loss_weight = loss_weight
        self.num_channels = num_channels
        kx, ky = _build_sobel_kernels(num_channels)
        # 用 buffer 保存核, 跟随 .to(device) 一起搬运, 不参与训练
        self.register_buffer('kx', kx, persistent=False)
        self.register_buffer('ky', ky, persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        gx_pred = _depthwise_conv(pred, self.kx)
        gy_pred = _depthwise_conv(pred, self.ky)
        gx_t = _depthwise_conv(target, self.kx)
        gy_t = _depthwise_conv(target, self.ky)
        loss = F.l1_loss(gx_pred, gx_t) + F.l1_loss(gy_pred, gy_t)
        return self.loss_weight * 0.5 * loss


@LOSS_REGISTRY.register()
class LaplacianLoss(nn.Module):
    """Laplacian 边缘 L1 损失: |Lap(pred) - Lap(target)|.

    捕捉二阶导数 (高频细节), 对极细纹理监督更直接.
    """

    def __init__(self, loss_weight: float = 1.0, num_channels: int = 4):
        super().__init__()
        self.loss_weight = loss_weight
        self.num_channels = num_channels
        k = _build_laplacian_kernel(num_channels)
        self.register_buffer('lap_k', k, persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        lap_pred = _depthwise_conv(pred, self.lap_k)
        lap_t = _depthwise_conv(target, self.lap_k)
        return self.loss_weight * F.l1_loss(lap_pred, lap_t)


# ============================================================================
# 可微 SSIM (单尺度 11x11 高斯窗) — 直接作用在 RAW 4 通道上, 通道间独立平均
# ============================================================================

def _gaussian_window(window_size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    return g / g.sum()


def _build_ssim_window(num_channels: int, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    g_1d = _gaussian_window(window_size, sigma)
    g_2d = g_1d.unsqueeze(1) @ g_1d.unsqueeze(0)
    g_2d = g_2d.expand(num_channels, 1, window_size, window_size).contiguous()
    return g_2d


def _ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window: torch.Tensor,
    window_size: int,
    data_range: float = 1.0,
) -> torch.Tensor:
    """逐通道 SSIM, 返回 (N, C, H', W') 的 SSIM 图."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    pad = window_size // 2
    groups = pred.shape[1]

    mu_p = F.conv2d(pred, window, padding=pad, groups=groups)
    mu_t = F.conv2d(target, window, padding=pad, groups=groups)
    mu_p2 = mu_p * mu_p
    mu_t2 = mu_t * mu_t
    mu_pt = mu_p * mu_t

    sigma_p2 = F.conv2d(pred * pred, window, padding=pad, groups=groups) - mu_p2
    sigma_t2 = F.conv2d(target * target, window, padding=pad, groups=groups) - mu_t2
    sigma_pt = F.conv2d(pred * target, window, padding=pad, groups=groups) - mu_pt

    num = (2 * mu_pt + c1) * (2 * sigma_pt + c2)
    den = (mu_p2 + mu_t2 + c1) * (sigma_p2 + sigma_t2 + c2)
    return num / den


@LOSS_REGISTRY.register()
class SSIMLoss(nn.Module):
    """1 - SSIM 损失 (可微), 用于结构相似性监督.

    Args:
        loss_weight: 损失权重.
        num_channels: 输入通道数 (RAW 默认 4).
        window_size: 高斯窗大小, 默认 11.
        sigma: 高斯窗标准差, 默认 1.5.
        data_range: 输入数据动态范围, 归一化 RAW 默认 1.0.
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        num_channels: int = 4,
        window_size: int = 11,
        sigma: float = 1.5,
        data_range: float = 1.0,
    ):
        super().__init__()
        self.loss_weight = loss_weight
        self.num_channels = num_channels
        self.window_size = window_size
        self.data_range = data_range
        window = _build_ssim_window(num_channels, window_size, sigma)
        self.register_buffer('window', window, persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ssim_map = _ssim(pred, target, self.window, self.window_size, self.data_range)
        return self.loss_weight * (1.0 - ssim_map.mean())


# ============================================================================
# 组合蒸馏损失: L1(输出) + Sobel + Laplacian + SSIM
# ============================================================================

@LOSS_REGISTRY.register()
class EdgeAwareDistillationLoss(nn.Module):
    """蒸馏组合损失: 输出 L1 + Sobel + Laplacian + SSIM.

    L = w_l1   * L1(s, t)
      + w_sob  * SobelL1(s, t)
      + w_lap  * LaplacianL1(s, t)
      + w_ssim * (1 - SSIM(s, t))

    对应到任务: 输出蒸馏 + 一阶/二阶边缘蒸馏 + 结构感知监督.

    Args:
        l1_weight: 输出 L1 权重, 默认 1.0.
        sobel_weight: Sobel 边缘权重, 默认 0.5.
        laplacian_weight: Laplacian 边缘权重, 默认 0.5.
        ssim_weight: SSIM 权重, 默认 0.5.
        loss_weight: 全局缩放因子, 默认 1.0.
        num_channels: 输入通道数, 默认 4 (RAW RGGB).
        ssim_window_size: SSIM 高斯窗大小, 默认 11.
        ssim_sigma: SSIM 高斯窗标准差, 默认 1.5.
        data_range: SSIM 数据范围, 默认 1.0.
    """

    def __init__(
        self,
        l1_weight: float = 1.0,
        sobel_weight: float = 0.5,
        laplacian_weight: float = 0.5,
        ssim_weight: float = 0.5,
        loss_weight: float = 1.0,
        num_channels: int = 4,
        ssim_window_size: int = 11,
        ssim_sigma: float = 1.5,
        data_range: float = 1.0,
    ):
        super().__init__()
        self.loss_weight = loss_weight
        self.l1_weight = l1_weight
        self.sobel_weight = sobel_weight
        self.laplacian_weight = laplacian_weight
        self.ssim_weight = ssim_weight

        sobel_kx, sobel_ky = _build_sobel_kernels(num_channels)
        lap_k = _build_laplacian_kernel(num_channels)
        ssim_w = _build_ssim_window(num_channels, ssim_window_size, ssim_sigma)
        self.register_buffer('sobel_kx', sobel_kx, persistent=False)
        self.register_buffer('sobel_ky', sobel_ky, persistent=False)
        self.register_buffer('lap_k', lap_k, persistent=False)
        self.register_buffer('ssim_window', ssim_w, persistent=False)
        self.ssim_window_size = ssim_window_size
        self.data_range = data_range

    def forward(self, student_output: torch.Tensor, teacher_output: torch.Tensor) -> torch.Tensor:
        loss = student_output.new_zeros(())

        if self.l1_weight > 0:
            loss = loss + self.l1_weight * F.l1_loss(student_output, teacher_output)

        if self.sobel_weight > 0:
            gx_s = _depthwise_conv(student_output, self.sobel_kx)
            gy_s = _depthwise_conv(student_output, self.sobel_ky)
            gx_t = _depthwise_conv(teacher_output, self.sobel_kx)
            gy_t = _depthwise_conv(teacher_output, self.sobel_ky)
            sobel_l = 0.5 * (F.l1_loss(gx_s, gx_t) + F.l1_loss(gy_s, gy_t))
            loss = loss + self.sobel_weight * sobel_l

        if self.laplacian_weight > 0:
            lap_s = _depthwise_conv(student_output, self.lap_k)
            lap_t = _depthwise_conv(teacher_output, self.lap_k)
            loss = loss + self.laplacian_weight * F.l1_loss(lap_s, lap_t)

        if self.ssim_weight > 0:
            ssim_map = _ssim(
                student_output, teacher_output,
                self.ssim_window, self.ssim_window_size, self.data_range,
            )
            loss = loss + self.ssim_weight * (1.0 - ssim_map.mean())

        return self.loss_weight * loss
