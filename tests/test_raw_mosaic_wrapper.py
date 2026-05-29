import pytest
import torch
from torch import nn

from led.archs.no_skip_denoise_arch import NoSkipDenoiseNetV2
from led.archs.raw_mosaic_wrapper_arch import RawMosaicDenoiseWrapper


class PassthroughNet(nn.Module):
    def forward(self, x):
        return x


def test_raw_mosaic_pack_depack_identity():
    wrapper = RawMosaicDenoiseWrapper(PassthroughNet())
    x = torch.arange(1 * 1 * 8 * 10, dtype=torch.float32).reshape(1, 1, 8, 10)

    output = wrapper(x)

    assert torch.equal(output, x)


def test_raw_mosaic_wrapper_preserves_shape_with_real_net():
    net = NoSkipDenoiseNetV2(inchannels=4, outchannels=4, channels=16)
    wrapper = RawMosaicDenoiseWrapper(net)
    x = torch.randn(1, 1, 256, 256)

    with torch.no_grad():
        output = wrapper(x)

    assert output.shape == x.shape


@pytest.mark.parametrize('shape', [(1, 1, 7, 10), (1, 1, 8, 9)])
def test_raw_mosaic_wrapper_rejects_odd_size(shape):
    wrapper = RawMosaicDenoiseWrapper(PassthroughNet())
    x = torch.randn(*shape)

    with pytest.raises(ValueError, match='偶数'):
        wrapper(x)


def test_raw_mosaic_wrapper_rejects_non_rggb_pattern():
    with pytest.raises(ValueError, match='RGGB'):
        RawMosaicDenoiseWrapper(PassthroughNet(), bayer_pattern='BGGR')
