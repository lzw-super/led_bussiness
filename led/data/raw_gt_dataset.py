from torch.utils import data as data
import numpy as np
import torch
import glob
from os import path as osp
from tqdm import tqdm

from led.utils.registry import DATASET_REGISTRY
from led.data.raw_utils import pack_raw_bayer
from led.data.noise_utils import VirtualNoisyPairGenerator

@DATASET_REGISTRY.register()
class RAWGTDataset(data.Dataset):
    def __init__(self, opt) -> None:
        super().__init__()
        self.opt = opt

        self.root_folder = opt['dataroot']
        self.postfix = opt.get('postfix', None)
        self.zero_clip = 0 if opt.get('zero_clip', True) else None
        self.ratio_range = list(opt.get('ratio_range', (100, 300)))
        self.ratio_range[-1] = self.ratio_range[-1] + 1
        ## previously only support npz
        # assert self.postfix == 'npz'
        self.data_paths = glob.glob(
            osp.join(self.root_folder, f'*.{self.postfix}' if self.postfix is not None else '*'))
        self.load_in_mem = opt.get('load_in_mem', False)
        if self.load_in_mem:
            self.datas = {
                data_path: self.depack_meta(data_path, self.postfix, True)
                for data_path in tqdm(self.data_paths, desc='loading data in mem...')
            }

    @staticmethod
    def depack_meta(meta_path, postfix='npz', to_tensor=True):
        if postfix == 'npz':
            meta = np.load(meta_path, allow_pickle=True)
            black_level = np.ascontiguousarray(meta['black_level'].copy().astype('float32'))
            white_level = np.ascontiguousarray(meta['white_level'].copy().astype('float32'))
            im = np.ascontiguousarray(meta['im'].copy().astype('float32'))
            wb = np.ascontiguousarray(meta['wb'].copy().astype('float32'))
            ccm = np.ascontiguousarray(meta['ccm'].copy().astype('float32'))
            meta.close()
        elif postfix == None:
            import rawpy
            ## using rawpy
            raw = rawpy.imread(meta_path)
            raw_vis = raw.raw_image_visible.copy()
            raw_pattern = raw.raw_pattern
            wb = np.array(raw.camera_whitebalance, dtype='float32').copy()
            wb /= wb[1]
            ccm = np.array(raw.rgb_camera_matrix[:3, :3],
                           dtype='float32').copy()
            black_level = np.array(raw.black_level_per_channel,
                                   dtype='float32').reshape(4, 1, 1)
            # FIX: 处理某些相机 white_level 不是4个值的情况
            if raw.camera_white_level_per_channel is not None:
                white_level = np.array(raw.camera_white_level_per_channel,
                                       dtype='float32')
            else:
                white_level = np.array(raw.white_level, dtype='float32')
            if white_level.size == 1:
                white_level = white_level.repeat(4)
            white_level = white_level.reshape(4, 1, 1)
            im = pack_raw_bayer(raw_vis, raw_pattern).astype('float32')
            raw.close()
        else:
            raise NotImplementedError

        if to_tensor:
            im = torch.from_numpy(im).float().contiguous()
            black_level = torch.from_numpy(black_level).float().contiguous()
            white_level = torch.from_numpy(white_level).float().contiguous()
            wb = torch.from_numpy(wb).float().contiguous()
            ccm = torch.from_numpy(ccm).float().contiguous()

        return im, \
               black_level, white_level, \
               wb, ccm

    def randint(self, *range):
        return torch.randint(*range, size=(1,)).item()

    def __getitem__(self, index):
        data_path = self.data_paths[index]
        ratio = self.randint(*self.ratio_range)

        if not self.load_in_mem:
            im, black_level, white_level, wb, ccm = self.depack_meta(data_path, self.postfix, True)
        else:
            im, black_level, white_level, wb, ccm = self.datas[data_path]

        if self.opt['crop_size'] is not None:
            _, H, W = im.shape
            crop_size = self.opt['crop_size']
            assert crop_size < H and crop_size < W
            if self.opt['phase'] == 'train':
                h_start = self.randint(0, H - crop_size)
                w_start = self.randint(0, W - crop_size)
            else:
                # center crop
                h_start = (H - crop_size) // 2
                w_start = (W - crop_size) // 2
            im_patch = im[:, h_start:h_start+crop_size, w_start:w_start+crop_size]
        else:
            im_patch = im

        lq_im_patch = im_patch
        gt_im_patch = im_patch

        return {
            'lq': lq_im_patch,
            'gt': gt_im_patch,
            'ratio': ratio,
            'black_level': black_level,
            'white_level': white_level,
            'wb': wb,
            'ccm': ccm,
            'lq_path': data_path,
            'gt_path': data_path,
        }

    def __len__(self):
        return len(self.data_paths)


@DATASET_REGISTRY.register()
class VirtualRAWGTDataset(data.Dataset):
    """Fixed virtual-noise validation dataset built from clean RAW GT files."""

    def __init__(self, opt) -> None:
        super().__init__()
        self.opt = opt
        self.root_folder = opt['dataroot']
        self.postfix = opt.get('postfix', 'npz')
        self.ratios = list(opt.get('ratios', [1, 10, 50]))
        self.crop_height = opt.get('crop_height', None)
        self.crop_width = opt.get('crop_width', None)
        self.target_black_level = float(opt.get('target_black_level', 65))
        self.target_white_level = float(opt.get('target_white_level', 1023))
        self.seed = int(opt.get('seed', 2022))
        self.vcam_id = opt.get('vcam_id', 0)
        self.lq_clip_min = opt.get('lq_clip_min', None)
        self.lq_clip_max = opt.get('lq_clip_max', None)

        noise_opt = dict(opt['noise_g'])
        noise_type = noise_opt.pop('type')
        if noise_type != 'VirtualNoisyPairGenerator':
            raise ValueError(f'Unsupported noise_g type for VirtualRAWGTDataset: {noise_type}')
        self.noise_g = VirtualNoisyPairGenerator(noise_opt, device='cpu')

        self.data_paths = self._build_data_paths(opt)
        max_samples = opt.get('max_samples', None)
        if max_samples is not None:
            self.data_paths = self.data_paths[:int(max_samples)]

    def _append_postfix(self, data_path):
        if self.postfix is None:
            return data_path
        suffix = f'.{self.postfix}'
        return data_path if data_path.endswith(suffix) else data_path + suffix

    def _build_data_paths(self, opt):
        data_pair_list = opt.get('data_pair_list', None)
        if data_pair_list is None:
            pattern = f'*.{self.postfix}' if self.postfix is not None else '*'
            return sorted(glob.glob(osp.join(self.root_folder, pattern)))

        paths, seen = [], set()
        with open(data_pair_list, 'r') as file:
            for line in file:
                parts = line.split()
                if len(parts) < 2:
                    continue
                gt_path = parts[1].lstrip('./')
                full_path = self._append_postfix(osp.join(self.root_folder, gt_path))
                if full_path not in seen:
                    paths.append(full_path)
                    seen.add(full_path)
        return paths

    def _center_crop(self, im):
        if self.crop_height is None or self.crop_width is None:
            return im
        _, height, width = im.shape
        assert self.crop_height <= height and self.crop_width <= width
        h_start = (height - self.crop_height) // 2
        w_start = (width - self.crop_width) // 2
        return im[:, h_start:h_start + self.crop_height, w_start:w_start + self.crop_width]

    def __getitem__(self, index):
        data_idx = index % len(self.data_paths)
        ratio_idx = index // len(self.data_paths)
        data_path = self.data_paths[data_idx]
        ratio = float(self.ratios[ratio_idx])

        im, black_level, white_level, wb, ccm = RAWGTDataset.depack_meta(data_path, self.postfix, True)
        gt = torch.clamp((im - black_level) / (white_level - black_level), 0, 1)
        gt = self._center_crop(gt)

        scale = torch.full((4, 1, 1), self.target_white_level - self.target_black_level)
        ratio_tensor = torch.tensor([ratio]).float()

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + index)
            gt_b, lq_b, _ = self.noise_g(
                gt.unsqueeze(0),
                scale.unsqueeze(0),
                ratio_tensor,
                self.vcam_id,
            )

        lq = lq_b.squeeze(0)
        if self.lq_clip_min is not None or self.lq_clip_max is not None:
            lq = torch.clamp(lq, min=self.lq_clip_min, max=self.lq_clip_max)

        base_path, _ = osp.splitext(data_path)
        return {
            'lq': lq,
            'gt': gt_b.squeeze(0),
            'ratio': torch.tensor(ratio).float(),
            'wb': wb,
            'ccm': ccm,
            'lq_path': f'{base_path}_virtual_r{ratio:g}.npz',
            'gt_path': data_path,
        }

    def __len__(self):
        return len(self.data_paths) * len(self.ratios)
