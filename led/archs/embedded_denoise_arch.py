"""
Embedded-friendly denoising networks for low-SRAM NPU deployment.

推荐优先级:

1. RepEdgeDownsampleDenoiseNet
   首选结构。先用 space_to_depth / PixelUnshuffle 把 RAW 四通道特征搬到低分辨率,
   主干只在 H/s x W/s 上计算和保存特征。训练期 RepEdgeConv 里有 3x3、1x1、
   identity、Sobel/Laplacian 边缘分支; 推理期可用 switch_to_deploy() 融合为单个
   3x3 Conv2d。适合 SRAM 最紧、NPU 算子希望尽量简单的部署场景。

2. CompactSkipRepDenoiseNet
   次选结构。借鉴 UNet-- 的思路, 不保存传统 U-Net 的多张高分辨率 skip feature,
   而是在 encoder 阶段把多尺度信息投影/累加到一个 H/4 x W/4 的 compact skip。
   如果完全去掉 skip 后边缘偏糊, 优先试这个。

3. PlainRepEdgeDenoiseNet
   保守 baseline。没有下采样和长 skip, 只有一串可重参数化 RepEdgeBlock。
   SRAM 生命周期简单, 但高分辨率主干计算量较大; 适合小图、裁块推理或做消融。

部署注意:
- 训练时使用 deploy=False。
- 训练完成后调用 model.switch_to_deploy(), 再导出 ONNX / 保存部署权重。
- deploy=True 主要用于加载已经融合后的部署权重。
- 主要算子: Conv2d, LeakyReLU/ReLU, Add, PixelShuffle(depth_to_space),
  PixelUnshuffle(space_to_depth), Pad。避免 Attention/Softmax/动态算子。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from led.utils.registry import ARCH_REGISTRY


EMBEDDED_DENOISE_ARCHS: List[Dict[str, object]] = [
    {
        "priority": 1,
        "name": "RepEdgeDownsampleDenoiseNet",
        "reason": "首选: 低分辨率主干 + 可融合边缘分支, SRAM 占用最低, NPU 算子最简单。",
        "best_for": "嵌入式部署、RAW 去噪、需要替代 U-Net 长 skip 的主方案。",
    },
    {
        "priority": 2,
        "name": "CompactSkipRepDenoiseNet",
        "reason": "次选: 只保留一个小尺寸 compact skip, 在低 SRAM 下补回类 U-Net 的边缘细节。",
        "best_for": "无 skip 模型偏糊, 但传统 U-Net skip SRAM 不可接受的场景。",
    },
    {
        "priority": 3,
        "name": "PlainRepEdgeDenoiseNet",
        "reason": "保守 baseline: 无长 skip、无下采样重排, 结构最直观, 方便消融和对照。",
        "best_for": "小分辨率输入、patch 推理、验证 RepEdgeBlock 是否有效。",
    },
]


def list_embedded_denoise_archs() -> List[Dict[str, object]]:
    """Return model recommendations with priority and selection reasons."""
    return EMBEDDED_DENOISE_ARCHS


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name in ("leaky_relu", "lrelu"):
        return nn.LeakyReLU(0.2, inplace=True)
    if name in ("identity", "none"):
        return nn.Identity()
    raise ValueError(f"Unsupported activation: {name}")


def _pad_to_multiple(
    x: torch.Tensor, multiple: int, mode: str = "constant"
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Pad H/W to a multiple and return original spatial size for later crop."""
    _, _, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return x, (h, w)


def _crop_to_size(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    h, w = size
    return x[:, :, :h, :w]


class SpaceToDepth(nn.Module):
    """NPU-friendly space_to_depth wrapper."""

    def __init__(self, block_size: int) -> None:
        super().__init__()
        self.op = nn.PixelUnshuffle(block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class DepthToSpace(nn.Module):
    """NPU-friendly depth_to_space wrapper."""

    def __init__(self, block_size: int) -> None:
        super().__init__()
        self.op = nn.PixelShuffle(block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class RepEdgeConv(nn.Module):
    """
    Re-parameterizable edge-aware convolution.

    Training graph:
        3x3 conv + 1x1 conv + optional identity + optional fixed edge kernels

    Deploy graph after switch_to_deploy():
        single 3x3 Conv2d

    The edge branch uses Sobel-x, Sobel-y and Laplacian kernels on each channel.
    It is linear and therefore exactly fusable into the 3x3 kernel.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
        deploy: bool = False,
        use_identity: bool = True,
        use_edge: bool = True,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        if dilation < 1:
            raise ValueError(f"dilation must be >= 1, got {dilation}")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.deploy = deploy
        self.dilation = dilation
        self.use_identity = use_identity and in_channels == out_channels
        self.use_edge = use_edge and in_channels == out_channels

        if deploy:
            # 部署态: 单个 3x3 卷积, dilation 与 padding 同步以保持空间尺寸
            self.fused_conv = nn.Conv2d(
                in_channels, out_channels, 3,
                padding=dilation, dilation=dilation, bias=bias,
            )
        else:
            self.conv3 = nn.Conv2d(
                in_channels, out_channels, 3,
                padding=dilation, dilation=dilation, bias=bias,
            )
            self.conv1 = nn.Conv2d(in_channels, out_channels, 1, padding=0, bias=bias)
            if self.use_edge:
                kernels = torch.tensor(
                    [
                        [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
                        [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
                        [[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]],
                    ],
                    dtype=torch.float32,
                )
                self.register_buffer("edge_kernels", kernels)
                self.edge_scale = nn.Parameter(torch.zeros(3, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.fused_conv(x)

        out = self.conv3(x) + self.conv1(x)
        if self.use_identity:
            out = out + x
        if self.use_edge:
            edge_weight = self._edge_weight()
            # edge 分支必须与 conv3 同 dilation, 否则融合数学不成立
            out = out + F.conv2d(
                x, edge_weight, bias=None, stride=1,
                padding=self.dilation, dilation=self.dilation,
            )
        return out

    def _edge_weight(self) -> torch.Tensor:
        weight = torch.zeros(
            self.out_channels,
            self.in_channels,
            3,
            3,
            dtype=self.edge_scale.dtype,
            device=self.edge_scale.device,
        )
        kernels = self.edge_kernels.to(dtype=self.edge_scale.dtype, device=self.edge_scale.device)
        for branch_idx in range(kernels.size(0)):
            scaled = self.edge_scale[branch_idx].view(-1, 1, 1) * kernels[branch_idx, 0]
            for channel_idx in range(self.out_channels):
                weight[channel_idx, channel_idx] = weight[channel_idx, channel_idx] + scaled[channel_idx]
        return weight

    def get_equivalent_kernel_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.deploy:
            return self.fused_conv.weight, self.fused_conv.bias

        kernel = self.conv3.weight
        bias = self.conv3.bias
        if bias is None:
            bias = torch.zeros(self.out_channels, dtype=kernel.dtype, device=kernel.device)

        kernel = kernel + F.pad(self.conv1.weight, (1, 1, 1, 1))
        if self.conv1.bias is not None:
            bias = bias + self.conv1.bias

        if self.use_identity:
            identity = torch.zeros_like(kernel)
            for channel_idx in range(self.out_channels):
                identity[channel_idx, channel_idx, 1, 1] = 1.0
            kernel = kernel + identity

        if self.use_edge:
            kernel = kernel + self._edge_weight().to(dtype=kernel.dtype, device=kernel.device)

        return kernel, bias

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return

        kernel, bias = self.get_equivalent_kernel_bias()
        # 融合后仍是 3x3 卷积, 但 dilation/padding 与训练态保持一致
        fused_conv = nn.Conv2d(
            self.in_channels, self.out_channels, 3,
            padding=self.dilation, dilation=self.dilation, bias=True,
        )
        fused_conv = fused_conv.to(device=kernel.device, dtype=kernel.dtype)
        fused_conv.weight.data.copy_(kernel.detach())
        fused_conv.bias.data.copy_(bias.detach())
        self.fused_conv = fused_conv

        for attr in ("conv3", "conv1", "edge_kernels", "edge_scale"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True


class RepEdgeBlock(nn.Module):
    """Small restoration block built from fusable RepEdgeConv branches."""

    def __init__(
        self,
        channels: int,
        activation: str = "leaky_relu",
        deploy: bool = False,
        use_edge: bool = True,
        residual: bool = False,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.conv1 = RepEdgeConv(
            channels, channels, deploy=deploy, use_edge=use_edge, dilation=dilation
        )
        self.act = _activation(activation)
        self.conv2 = RepEdgeConv(
            channels, channels, deploy=deploy, use_edge=use_edge, dilation=dilation
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.act(self.conv1(x)))
        if self.residual:
            out = out + x
        return self.act(out)

    def switch_to_deploy(self) -> None:
        self.conv1.switch_to_deploy()
        self.conv2.switch_to_deploy()


class ConvAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1,
                 activation: str = "leaky_relu") -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.act = _activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class UpPixelShuffle(nn.Module):
    """Conv + PixelShuffle upsampler. Uses depth_to_space in exported graphs."""

    def __init__(self, in_channels: int, out_channels: int, activation: str = "leaky_relu") -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * 4, 3, padding=1)
        self.shuffle = DepthToSpace(2)
        self.act = _activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.shuffle(self.conv(x)))


def _switch_repedges_to_deploy(module: nn.Module) -> None:
    for child in module.children():
        if hasattr(child, "switch_to_deploy"):
            child.switch_to_deploy()
        else:
            _switch_repedges_to_deploy(child)


@ARCH_REGISTRY.register()
class RepEdgeDownsampleDenoiseNet(nn.Module):
    """
    Priority 1: lowest-SRAM deployment candidate.

    Structure:
        input -> pad -> space_to_depth(s) -> low-res RepEdge trunk
              -> depth_to_space(s) -> image residual -> crop

    Choose this first when the embedded target cannot afford U-Net skip buffers.
    The only high-resolution tensor retained for a late add is the image itself,
    not a high-dimensional encoder feature map.
    """

    def __init__(
        self,
        img_channel: int = 4,
        width: int = 32,
        num_blocks: int = 8,
        downscale: int = 2,
        activation: str = "leaky_relu",
        residual: bool = True,
        block_residual: bool = False,
        use_edge: bool = True,
        deploy: bool = False,
        pad_mode: str = "constant",
    ) -> None:
        super().__init__()
        if downscale not in (1, 2, 4):
            raise ValueError(f"downscale must be 1, 2 or 4, got {downscale}")

        self.img_channel = img_channel
        self.downscale = downscale
        self.residual = residual
        self.pad_mode = pad_mode
        in_channels = img_channel * downscale * downscale

        self.down = SpaceToDepth(downscale) if downscale > 1 else nn.Identity()
        self.intro = ConvAct(in_channels, width, 3, activation=activation)
        self.body = nn.Sequential(
            *[
                RepEdgeBlock(
                    width,
                    activation=activation,
                    deploy=deploy,
                    use_edge=use_edge,
                    residual=block_residual,
                )
                for _ in range(num_blocks)
            ]
        )
        self.ending = nn.Conv2d(width, in_channels, 3, padding=1)
        self.up = DepthToSpace(downscale) if downscale > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, size = _pad_to_multiple(x, self.downscale, self.pad_mode)
        low = self.down(x)
        low = self.intro(low)
        low = self.body(low)
        low = self.ending(low)
        out = self.up(low)
        if self.residual:
            out = out + x
        out = _crop_to_size(out, size)
        return out

    def switch_to_deploy(self) -> None:
        _switch_repedges_to_deploy(self)


@ARCH_REGISTRY.register()
class CompactSkipRepDenoiseNet(nn.Module):
    """
    Priority 2: UNet-- inspired compact-skip model.

    Instead of saving encoder feature maps at H, H/2 and H/4, each encoder stage
    immediately projects its information into one compact H/4 feature map. The
    decoder only reads this small compact skip, so SRAM pressure is much lower
    than a normal U-Net while retaining some fine-detail guidance.
    """

    def __init__(
        self,
        img_channel: int = 4,
        width: int = 16,
        compact_channels: int = 16,
        enc_blocks: int = 1,
        middle_blocks: int = 4,
        dec_blocks: int = 1,
        activation: str = "leaky_relu",
        residual: bool = True,
        block_residual: bool = False,
        use_edge: bool = True,
        deploy: bool = False,
        pad_mode: str = "constant",
    ) -> None:
        super().__init__()
        self.residual = residual
        self.pad_mode = pad_mode

        c1 = width
        c2 = width * 2
        c3 = width * 4

        self.intro = ConvAct(img_channel, c1, 3, activation=activation)
        self.enc1 = nn.Sequential(
            *[
                RepEdgeBlock(c1, activation=activation, deploy=deploy, use_edge=use_edge, residual=block_residual)
                for _ in range(enc_blocks)
            ]
        )
        self.skip1_to_compact = nn.Conv2d(c1, compact_channels, 3, stride=4, padding=1)

        self.down1 = ConvAct(c1, c2, 3, stride=2, activation=activation)
        self.enc2 = nn.Sequential(
            *[
                RepEdgeBlock(c2, activation=activation, deploy=deploy, use_edge=use_edge, residual=block_residual)
                for _ in range(enc_blocks)
            ]
        )
        self.skip2_to_compact = nn.Conv2d(c2, compact_channels, 3, stride=2, padding=1)

        self.down2 = ConvAct(c2, c3, 3, stride=2, activation=activation)
        self.enc3 = nn.Sequential(
            *[
                RepEdgeBlock(c3, activation=activation, deploy=deploy, use_edge=use_edge, residual=block_residual)
                for _ in range(enc_blocks)
            ]
        )
        self.skip3_to_compact = nn.Conv2d(c3, compact_channels, 1)

        self.compact_to_latent = nn.Conv2d(compact_channels, c3, 1)
        self.middle = nn.Sequential(
            *[
                RepEdgeBlock(c3, activation=activation, deploy=deploy, use_edge=use_edge, residual=block_residual)
                for _ in range(middle_blocks)
            ]
        )

        self.up2 = UpPixelShuffle(c3, c2, activation=activation)
        self.dec2 = nn.Sequential(
            *[
                RepEdgeBlock(c2, activation=activation, deploy=deploy, use_edge=use_edge, residual=block_residual)
                for _ in range(dec_blocks)
            ]
        )
        self.up1 = UpPixelShuffle(c2, c1, activation=activation)
        self.dec1 = nn.Sequential(
            *[
                RepEdgeBlock(c1, activation=activation, deploy=deploy, use_edge=use_edge, residual=block_residual)
                for _ in range(dec_blocks)
            ]
        )
        self.ending = nn.Conv2d(c1, img_channel, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, size = _pad_to_multiple(x, 4, self.pad_mode)
        inp = x

        e1 = self.enc1(self.intro(x))
        compact = self.skip1_to_compact(e1)

        e2 = self.enc2(self.down1(e1))
        compact = compact + self.skip2_to_compact(e2)

        e3 = self.enc3(self.down2(e2))
        compact = compact + self.skip3_to_compact(e3)

        x = e3 + self.compact_to_latent(compact)
        x = self.middle(x)
        x = self.dec2(self.up2(x))
        x = self.dec1(self.up1(x))
        out = self.ending(x)
        if self.residual:
            out = out + inp
        return _crop_to_size(out, size)

    def switch_to_deploy(self) -> None:
        _switch_repedges_to_deploy(self)


@ARCH_REGISTRY.register()
class PlainRepEdgeDenoiseNet(nn.Module):
    """
    Priority 3: plain no-long-skip RepEdge baseline.

    This keeps the graph as a simple stack of Conv/Activation blocks. It has no
    downsampling, no encoder-decoder skip and no feature concat, so activation
    lifetime is easy to reason about. Use it as an ablation or for small patches.
    """

    def __init__(
        self,
        img_channel: int = 4,
        width: int = 32,
        num_blocks: int = 8,
        activation: str = "leaky_relu",
        residual: bool = True,
        block_residual: bool = False,
        use_edge: bool = True,
        deploy: bool = False,
        dilations: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        self.residual = residual
        # 多尺度 dilation pattern: 自动 cycle 到 num_blocks 长度.
        # 例: dilations=[1, 2, 4], num_blocks=8 -> [1, 2, 4, 1, 2, 4, 1, 2]
        # 不传或传 None 时退化为 dilation=1, 与原版完全等价.
        if dilations is None:
            dilation_list = [1] * num_blocks
        else:
            dilation_list = [int(dilations[i % len(dilations)]) for i in range(num_blocks)]
        self.dilations = dilation_list

        self.intro = ConvAct(img_channel, width, 3, activation=activation)
        self.body = nn.Sequential(
            *[
                RepEdgeBlock(
                    width,
                    activation=activation,
                    deploy=deploy,
                    use_edge=use_edge,
                    residual=block_residual,
                    dilation=dilation_list[i],
                )
                for i in range(num_blocks)
            ]
        )
        self.ending = nn.Conv2d(width, img_channel, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.ending(self.body(self.intro(x)))
        if self.residual:
            out = out + x
        return out

    def switch_to_deploy(self) -> None:
        _switch_repedges_to_deploy(self)
