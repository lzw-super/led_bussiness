"""
单通道 Bayer Mosaic 去噪模型

继承 RAWImageDenoisingModel，在 noise_g 调用前后做 1ch↔4ch pack/unpack。
原 VirtualNoisyPairGenerator 与已有预训练 noise_g 权重 (predefined_noise_g)
均为 4 通道硬编码，复用它们的代价是临时 pack。

数据流（训练，optimize_parameters）:
    self.gt [B,1,H,W] raw 值域
      → pack → gt_4ch [B,4,H/2,W/2]
      → (gt - bl) / scale 归一化
      → noise_g(gt_4ch, scale, ratio) → (gt_4ch, lq_4ch) 均 in [0,1]
      → unpack → self.gt, self.lq [B,1,H,W] in [0,1]
      → net_g(self.lq) → output
      → L1Loss(output, self.gt)

数据流（验证，feed_data → test）:
    data[lq/gt] [B,1,H,W] raw 值域
      → pack → 减黑电平 / 除 scale → unpack
      → self.lq, self.gt [B,1,H,W] in [0,1]
      → net_g(self.lq) → output
"""

from collections import OrderedDict
import numpy as np
import torch

from led.archs.repnr_utils import RepNRBase
from led.models.raw_image_denoising_model import RAWImageDenoisingModel
from led.utils.registry import MODEL_REGISTRY


def pack_raw_bayer_torch(mono, raw_pattern):
    """[B, 1, H, W] + raw_pattern[2,2] → [B, 4, H/2, W/2]，RGBG 顺序

    raw_pattern: torch.Tensor 或 np.ndarray，2x2 矩阵，元素为 0=R, 1=G1, 2=B, 3=G2
    """
    if isinstance(raw_pattern, torch.Tensor):
        rp = raw_pattern.cpu().numpy()
    else:
        rp = raw_pattern

    R = np.argwhere(rp == 0)[0]
    G1 = np.argwhere(rp == 1)[0]
    B = np.argwhere(rp == 2)[0]
    G2 = np.argwhere(rp == 3)[0]

    return torch.stack([
        mono[:, 0, R[0]::2,  R[1]::2],
        mono[:, 0, G1[0]::2, G1[1]::2],
        mono[:, 0, B[0]::2,  B[1]::2],
        mono[:, 0, G2[0]::2, G2[1]::2],
    ], dim=1)


def unpack_raw_bayer_torch(packed, raw_pattern):
    """[B, 4, H/2, W/2] → [B, 1, H, W]，pack 的逆操作"""
    if isinstance(raw_pattern, torch.Tensor):
        rp = raw_pattern.cpu().numpy()
    else:
        rp = raw_pattern

    b, _, h, w = packed.shape
    out = packed.new_zeros(b, 1, h * 2, w * 2)
    positions = [tuple(np.argwhere(rp == i)[0]) for i in range(4)]
    for c, (i, j) in enumerate(positions):
        out[:, 0, i::2, j::2] = packed[:, c]
    return out


@MODEL_REGISTRY.register()
class RAWImageDenoisingModelMono(RAWImageDenoisingModel):
    """单通道 Bayer mosaic 去噪模型"""

    def feed_data(self, data):
        super().feed_data(data)
        # raw_pattern: dataset 返回 [B,2,2]，同 batch 一致，取 [0]
        self.raw_pattern = data['raw_pattern'][0]

        # 验证集：dataset 不走 noise_g，需要在此完成 1ch→pack→归一化→unpack→1ch
        # 训练集：归一化与加噪在 optimize_parameters 中处理
        if not self.is_train:
            with torch.no_grad():
                gt_4ch = pack_raw_bayer_torch(self.gt, self.raw_pattern)
                lq_4ch = pack_raw_bayer_torch(self.lq, self.raw_pattern)
                scale = self.white_level - self.black_level
                # (im - bl) / scale 归一化到 [0,1]
                gt_4ch = (gt_4ch - self.black_level) / scale
                lq_4ch = (lq_4ch - self.black_level) / scale
                # lq 按曝光比拉亮到 GT 同水平（等价于 PairedRAWDataset 末尾的 lq*ratio clip）
                ratio_view = self.ratio.view(-1, 1, 1, 1).float()
                lq_4ch = torch.clamp(lq_4ch * ratio_view, 0.0, 1.0)
                gt_4ch = torch.clamp(gt_4ch, 0.0, 1.0)
                self.gt = unpack_raw_bayer_torch(gt_4ch, self.raw_pattern)
                self.lq = unpack_raw_bayer_torch(lq_4ch, self.raw_pattern)

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()

        if hasattr(self, 'noise_g'):
            self.camera_id = torch.randint(0, len(self.noise_g), (1,)).item()
            with torch.no_grad():
                # 1ch → 4ch（raw 值域）
                gt_4ch = pack_raw_bayer_torch(self.gt, self.raw_pattern)

                # 父类逻辑: (gt - bl) / scale 归一化
                scale = self.white_level - self.black_level
                gt_4ch = (gt_4ch - self.black_level) / scale

                # 加噪：返回 (gt, lq, metadata)，gt/lq 均 4ch、in [0,1]
                gt_4ch, lq_4ch, self.curr_metadata = self.noise_g(
                    gt_4ch, scale, self.ratio, self.camera_id)

                if self.augment is not None:
                    gt_4ch, lq_4ch = self.augment(gt_4ch, lq_4ch)

                # 4ch → 1ch 喂网络
                self.gt = unpack_raw_bayer_torch(gt_4ch, self.raw_pattern)
                self.lq = unpack_raw_bayer_torch(lq_4ch, self.raw_pattern)

        if isinstance(self.net_g, RepNRBase):
            self.output = self.net_g(self.lq, self.camera_id)
        else:
            self.output = self.net_g(self.lq)

        l_total = 0
        loss_dict = OrderedDict()
        l_pix = self.cri_pix(self.output, self.gt)
        l_total += l_pix
        loss_dict['l_pix'] = l_pix

        l_total.backward()
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
