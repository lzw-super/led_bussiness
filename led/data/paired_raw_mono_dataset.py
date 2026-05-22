"""
1 通道 Bayer mosaic 配对验证集（short/long 通过 txt 配对）

与 PairedRAWDataset 的差异：
- im 字段为 [1, H, W] mosaic（未 pack 成 4 通道）
- 返回字典中额外包含 raw_pattern [2,2] int64
- depack_meta 返回原始 raw 值域（不做归一化），归一化在 RAWImageDenoisingModelMono.feed_data 中走
  pack→(im-bl)/scale→unpack，与训练侧保持一致
"""

import re
from torch.utils import data as data
import numpy as np
import torch
from os import path as osp
from tqdm import tqdm

from led.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class PairedRAWMonoDataset(data.Dataset):
    """1 通道 Bayer mosaic 配对验证集

    npz 必含字段：
        im=[1,H,W] uint16/float
        raw_pattern=[2,2] int  (0=R, 1=G1, 2=B, 3=G2)
        black_level=[4,1,1] float, white_level=[4,1,1] float
        wb=[4] float, ccm=[3,3] float

    txt 行格式（同 PairedRAWDataset）：
        ./short/xxx_0.1s.ARW ./long/xxx_10s.ARW
    """

    def __init__(self, opt) -> None:
        super().__init__()
        self.opt = opt
        self.root_folder = opt['dataroot']
        self.postfix = opt.get('postfix', None)
        self.which_meta = opt.get('which_meta', 'gt')
        self.zero_clip = 0 if opt.get('zero_clip', True) else None
        self.load_in_mem = opt.get('load_in_mem', False)

        self.lq_paths, self.gt_paths, self.ratios = [], [], []
        with open(opt['data_pair_list'], 'r') as data_pair_list:
            pairs = data_pair_list.readlines()
            for pair in pairs:
                lq, gt = pair.split(' ')[:2]
                gt = gt.rstrip('\n')
                shutter_lq = float(re.search(r'_(\d+(\.\d+)?)s.', lq).group(0)[1:-2])
                shutter_gt = float(re.search(r'_(\d+(\.\d+)?)s.', gt).group(0)[1:-2])
                ratio = min(shutter_gt / shutter_lq, 300)
                self.lq_paths.append(osp.join(self.root_folder, lq))
                self.gt_paths.append(osp.join(self.root_folder, gt))
                self.ratios.append(ratio)

        if self.load_in_mem:
            get_data_path = lambda x: '.'.join([x, self.postfix]) if self.postfix is not None else x
            self.lqs = {
                get_data_path(p): self.depack_meta(get_data_path(p), self.postfix)
                for p in tqdm(set(self.lq_paths), desc='load lq mono metas in mem...')
            }
            self.gts = {
                get_data_path(p): self.depack_meta(get_data_path(p), self.postfix)
                for p in tqdm(set(self.gt_paths), desc='load gt mono metas in mem...')
            }

    @staticmethod
    def depack_meta(meta_path, postfix='npz', to_tensor=True):
        """读取 1 通道 mosaic + 元数据（raw 值域，不做归一化）"""
        if postfix == 'npz':
            meta = np.load(meta_path, allow_pickle=True)
            im = np.ascontiguousarray(meta['im'].copy().astype('float32'))
            black_level = np.ascontiguousarray(meta['black_level'].copy().astype('float32'))
            white_level = np.ascontiguousarray(meta['white_level'].copy().astype('float32'))
            wb = np.ascontiguousarray(meta['wb'].copy().astype('float32'))
            ccm = np.ascontiguousarray(meta['ccm'].copy().astype('float32'))
            raw_pattern = np.ascontiguousarray(meta['raw_pattern'].copy().astype('int64'))
            meta.close()
        elif postfix is None:
            import rawpy
            raw = rawpy.imread(meta_path)
            raw_vis = raw.raw_image_visible.copy()
            raw_pattern = np.array(raw.raw_pattern, dtype='int64')
            wb = np.array(raw.camera_whitebalance, dtype='float32').copy()
            wb /= wb[1]
            ccm = np.array(raw.rgb_camera_matrix[:3, :3], dtype='float32').copy()
            black_level = np.array(raw.black_level_per_channel, dtype='float32').reshape(4, 1, 1)
            if raw.camera_white_level_per_channel is not None:
                white_level = np.array(raw.camera_white_level_per_channel, dtype='float32')
            else:
                white_level = np.array(raw.white_level, dtype='float32')
            if white_level.size == 1:
                white_level = white_level.repeat(4)
            white_level = white_level.reshape(4, 1, 1)
            H, W = raw_vis.shape
            if H % 2 == 1:
                H -= 1
            if W % 2 == 1:
                W -= 1
            im = raw_vis[:H, :W][np.newaxis, :, :].astype('float32')
            raw.close()
        else:
            raise NotImplementedError

        if to_tensor:
            im = torch.from_numpy(im).float().contiguous()
            black_level = torch.from_numpy(black_level).float().contiguous()
            white_level = torch.from_numpy(white_level).float().contiguous()
            wb = torch.from_numpy(wb).float().contiguous()
            ccm = torch.from_numpy(ccm).float().contiguous()
            raw_pattern = torch.from_numpy(raw_pattern).long().contiguous()

        return im, black_level, white_level, wb, ccm, raw_pattern

    def __getitem__(self, index):
        lq_path = self.lq_paths[index]
        gt_path = self.gt_paths[index]
        ratio = self.ratios[index]

        if self.postfix is not None:
            lq_path = '.'.join([lq_path, self.postfix])
            gt_path = '.'.join([gt_path, self.postfix])

        if not self.load_in_mem:
            lq_im, lq_bl, lq_wl, lq_wb, lq_ccm, lq_rp = self.depack_meta(lq_path, self.postfix)
            gt_im, gt_bl, gt_wl, gt_wb, gt_ccm, gt_rp = self.depack_meta(gt_path, self.postfix)
        else:
            lq_im, lq_bl, lq_wl, lq_wb, lq_ccm, lq_rp = self.lqs[lq_path]
            gt_im, gt_bl, gt_wl, gt_wb, gt_ccm, gt_rp = self.gts[gt_path]

        # crop
        if self.opt.get('crop_size', None) is not None:
            _, H, W = lq_im.shape
            crop_size = self.opt['crop_size']
            assert crop_size <= H and crop_size <= W
            assert crop_size % 2 == 0, 'crop_size 必须为偶数（保 Bayer 对齐）'
            # center crop（验证时不做随机）
            h_start = ((H - crop_size) // 2) & ~1
            w_start = ((W - crop_size) // 2) & ~1
            lq_im = lq_im[:, h_start:h_start + crop_size, w_start:w_start + crop_size]
            gt_im = gt_im[:, h_start:h_start + crop_size, w_start:w_start + crop_size]

        # gt/lq 均保持 raw 值域；black/white_level/raw_pattern 取自 GT（与训练 noise_g 一致）
        return {
            'lq': lq_im,
            'gt': gt_im,
            'ratio': torch.tensor(ratio).float(),
            'black_level': gt_bl,
            'white_level': gt_wl,
            'wb': gt_wb if self.which_meta == 'gt' else lq_wb,
            'ccm': gt_ccm if self.which_meta == 'gt' else lq_ccm,
            'raw_pattern': gt_rp,
            'lq_path': lq_path,
            'gt_path': gt_path,
        }

    def __len__(self):
        return len(self.lq_paths)
