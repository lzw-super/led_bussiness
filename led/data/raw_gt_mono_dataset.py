"""
1 通道 Bayer mosaic 数据集（未 pack）
配套 NoSkipDenoiseNetMono 训练
"""

from torch.utils import data as data
import numpy as np
import torch
import glob
from os import path as osp
from tqdm import tqdm

from led.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class RAWGTMonoDataset(data.Dataset):
    """1 通道 Bayer mosaic 数据集

    npz 必含字段：
        im=[1,H,W] uint16
        raw_pattern=[2,2] int  (0=R, 1=G1, 2=B, 3=G2)
        black_level=[4,1,1] float
        white_level=[4,1,1] float
        wb=[4] float
        ccm=[3,3] float
    """

    def __init__(self, opt) -> None:
        super().__init__()
        self.opt = opt
        self.root_folder = opt['dataroot']
        self.postfix = opt.get('postfix', None)
        self.zero_clip = 0 if opt.get('zero_clip', True) else None
        self.ratio_range = list(opt.get('ratio_range', (100, 300)))
        self.ratio_range[-1] = self.ratio_range[-1] + 1

        self.data_paths = glob.glob(
            osp.join(self.root_folder,
                     f'*.{self.postfix}' if self.postfix is not None else '*'))
        self.load_in_mem = opt.get('load_in_mem', False)
        if self.load_in_mem:
            self.datas = {
                p: self.depack_meta(p, self.postfix, True)
                for p in tqdm(self.data_paths, desc='loading mono data in mem...')
            }

    @staticmethod
    def depack_meta(meta_path, postfix='npz', to_tensor=True):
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

    def randint(self, *range_):
        return torch.randint(*range_, size=(1,)).item()

    def __getitem__(self, index):
        data_path = self.data_paths[index]
        ratio = self.randint(*self.ratio_range)

        if not self.load_in_mem:
            im, black_level, white_level, wb, ccm, raw_pattern = \
                self.depack_meta(data_path, self.postfix, True)
        else:
            im, black_level, white_level, wb, ccm, raw_pattern = self.datas[data_path]

        crop_size = self.opt.get('crop_size', None)
        if crop_size is not None:
            _, H, W = im.shape
            assert crop_size <= H and crop_size <= W, f'crop_size {crop_size} > H/W {H}/{W}'
            assert crop_size % 2 == 0, 'crop_size 必须为偶数（保 Bayer 对齐）'
            if self.opt.get('phase', 'train') == 'train':
                h_start = self.randint(0, H - crop_size + 1) if H > crop_size else 0
                w_start = self.randint(0, W - crop_size + 1) if W > crop_size else 0
            else:
                h_start = (H - crop_size) // 2
                w_start = (W - crop_size) // 2
            # 起点强制偶数（保 Bayer 2x2 对齐）
            h_start = h_start & ~1
            w_start = w_start & ~1
            im_patch = im[:, h_start:h_start + crop_size, w_start:w_start + crop_size]
        else:
            im_patch = im

        return {
            'lq': im_patch,
            'gt': im_patch,
            'ratio': ratio,
            'black_level': black_level,
            'white_level': white_level,
            'wb': wb,
            'ccm': ccm,
            'raw_pattern': raw_pattern,
            'lq_path': data_path,
            'gt_path': data_path,
        }

    def __len__(self):
        return len(self.data_paths)
