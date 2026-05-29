import torch
from torch import nn

from led.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class RawMosaicDenoiseWrapper(nn.Module):
    def __init__(self, net, bayer_pattern='RGGB'):
        super().__init__()
        if bayer_pattern != 'RGGB':
            raise ValueError(f'当前仅支持 RGGB Bayer pattern，收到: {bayer_pattern}')
        self.net = net
        self.bayer_pattern = bayer_pattern

    def forward(self, x):
        if not torch.onnx.is_in_onnx_export():
            if x.size(1) != 1:
                raise ValueError(f'输入必须是 1 通道 RAW mosaic，收到 {x.size(1)} 通道')
            if x.size(2) % 2 != 0 or x.size(3) % 2 != 0:
                raise ValueError(f'输入高宽必须为偶数，收到 {x.size(2)}x{x.size(3)}')

        packed = self._pack_rggb(x)
        output = self.net(packed)
        return self._depack_rggb(output)

    def _pack_rggb(self, x):
        r = x[:, :, 0::2, 0::2]
        g1 = x[:, :, 0::2, 1::2]
        b = x[:, :, 1::2, 1::2]
        g2 = x[:, :, 1::2, 0::2]
        return torch.cat((r, g1, b, g2), dim=1)

    def _depack_rggb(self, x):
        r = x[:, 0:1]
        g1 = x[:, 1:2]
        b = x[:, 2:3]
        g2 = x[:, 3:4]
        top = torch.stack((r, g1), dim=-1).reshape(x.size(0), 1, x.size(2), x.size(3) * 2)
        bottom = torch.stack((g2, b), dim=-1).reshape(x.size(0), 1, x.size(2), x.size(3) * 2)
        return torch.stack((top, bottom), dim=-2).reshape(x.size(0), 1, x.size(2) * 2, x.size(3) * 2)
