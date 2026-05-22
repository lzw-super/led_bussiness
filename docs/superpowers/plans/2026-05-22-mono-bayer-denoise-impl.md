# 单通道 Bayer Mosaic 去噪网络 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** 实现 NoSkipDenoiseNetMono 单通道 Bayer mosaic 去噪网络及配套数据/模型/训练 pipeline。

**Architecture:** 网络全程 1 通道；预处理与 Dataset 输出 1 通道 mosaic；Model 子类在 optimize_parameters 中临时 pack 成 4 通道复用原 VirtualNoisyPairGenerator 加噪，再 unpack 回 1 通道喂网络。所有改动以新文件形式存在，不动旧代码。

**Tech Stack:** PyTorch / BasicSR / rawpy / numpy

**Spec:** docs/superpowers/specs/2026-05-22-mono-bayer-denoise-design.md

---

## 文件结构总览

### 新增（12 个）

| # | 路径 | 责任 |
|---|---|---|
| 1 | `led/archs/no_skip_denoise_mono_arch.py` | NoSkipDenoiseNetMono 网络定义 + self-test 指标打印 |
| 2 | `led/data/raw_gt_mono_dataset.py` | RAWGTMonoDataset，加载 1 通道 mosaic npz |
| 3 | `led/models/raw_image_denoising_model_mono.py` | RAWImageDenoisingModelMono + pack/unpack torch 工具 |
| 4 | `scripts/data_preparation/extract_bayer_mono_subimages.py` | 切 patch 保存 1 通道 mosaic |
| 5 | `scripts/data_preparation/bayer_mono_to_npy.py` | 全图保存 1 通道 mosaic |
| 6 | `quick_op/preprocess_mono.sh` | 串联两个预处理脚本 |
| 7 | `quick_op/pretrain_mono.sh` | 训练启动脚本 |
| 8 | `options/base/network_g/no_skip_denoise_net_mono.yaml` | 网络 yaml |
| 9 | `options/base/dataset/pretrain/SID_raw_gt_mono.yaml` | 训练集 yaml |
| 10 | `options/base/dataset/test/SID_SonyA7S2_val_split_mono.yaml` | 验证集 yaml |
| 11 | `options/base/pretrain/no_skip_denoise_net_mono.yaml` | 训练策略 yaml |
| 12 | `options/LED/pretrain/NoSkipDenoiseNetMono_Pretrain.yaml` | 主 yaml |

### 不改动（旧文件）

`led/archs/no_skip_denoise_arch.py`、`led/data/raw_gt_dataset.py`、`led/models/raw_image_denoising_model.py`、`scripts/data_preparation/*_with_metadata.py`、`scripts/data_preparation/bayer_to_npy.py`、`quick_op/preprocess.sh` 全部保留。

### 实现重要发现（read source 之后修正）

阅读 `led/models/raw_image_denoising_model.py:137-150` 后确认：父类的归一化 `(gt - black_level) / scale` 与 `noise_g(...)` 调用都在 **`optimize_parameters` 中**（不是 `feed_data`）。因此 Mono 子类需要 override 的是 `optimize_parameters`（训练加噪桥接）+ `feed_data`（验证集归一化桥接），而不是 spec 第 6 节简写的"只 override feed_data"。Plan 中按真实位置实现。

---

### Task 1: NoSkipDenoiseNetMono 网络定义 + 自测

**Files:**
- Create: `led/archs/no_skip_denoise_mono_arch.py`

- [ ] **Step 1: 创建网络文件**

复制 `no_skip_denoise_arch.py` 的 `DepthwiseSeparableConv` 类（不依赖 V2 的 DilatedBlock），新建 `NoSkipDenoiseNetMono` 类，inchannels=1, outchannels=1。

```python
# led/archs/no_skip_denoise_mono_arch.py
"""
单通道 Bayer Mosaic 去噪网络 (NoSkipDenoiseNetMono)
与 NoSkipDenoiseNetV2 骨架一致，仅输入/输出通道改为 1
参数量: ~144.3k (channels=16)
"""

from led.utils.registry import ARCH_REGISTRY
import torch
from torch import nn
from torch.nn import functional as F
from led.utils.model_info import print_model_info, calculate_flops


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积（与 NoSkipDenoiseNetV2 一致）"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


@ARCH_REGISTRY.register()
class NoSkipDenoiseNetMono(nn.Module):
    """单通道 Bayer Mosaic 去噪网络
    输入/输出: [B, 1, H, W]，H,W 任意（内部 pad 到 8 的倍数）
    """
    def __init__(self, inchannels=1, outchannels=1, channels=16) -> None:
        super().__init__()

        # 输入层: Conv2d(1→16)
        self.input_conv = nn.Conv2d(inchannels, channels, kernel_size=3, padding=1)

        # 编码器
        self.enc1 = DepthwiseSeparableConv(channels, channels * 2)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DepthwiseSeparableConv(channels * 2, channels * 4)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DepthwiseSeparableConv(channels * 4, channels * 6)
        self.pool3 = nn.MaxPool2d(2)

        # 瓶颈层
        self.bottleneck = nn.Sequential(
            nn.Conv2d(channels * 6, channels * 6, kernel_size=3, padding=2, dilation=2),
            nn.LeakyReLU(0.2),
            DepthwiseSeparableConv(channels * 6, channels * 6),
            nn.LeakyReLU(0.2)
        )

        # 解码器
        self.up3 = nn.ConvTranspose2d(channels * 6, channels * 4, kernel_size=2, stride=2)
        self.dec3 = DepthwiseSeparableConv(channels * 4, channels * 4)
        self.up2 = nn.ConvTranspose2d(channels * 4, channels * 2, kernel_size=2, stride=2)
        self.dec2 = DepthwiseSeparableConv(channels * 2, channels * 2)
        self.up1 = nn.ConvTranspose2d(channels * 2, channels, kernel_size=2, stride=2)
        self.dec1 = DepthwiseSeparableConv(channels, channels)

        # 输出层: Conv2d(16→1)
        self.output_conv = nn.Conv2d(channels, outchannels, kernel_size=1)

    def _check_and_padding(self, x):
        _, _, h, w = x.size()
        stride = 8
        dh, dw = -h % stride, -w % stride
        top_pad, left_pad = dh // 2, dw // 2
        self.crop_indices = (left_pad, w + left_pad, top_pad, h + top_pad)
        return F.pad(x, (left_pad, dw - left_pad, top_pad, dh - top_pad), mode="reflect")

    def _check_and_crop(self, x):
        left, right, top, bottom = self.crop_indices
        return x[:, :, top:bottom, left:right]

    def forward(self, x):
        x = self._check_and_padding(x)
        x = F.leaky_relu(self.input_conv(x), 0.2)
        enc1 = self.pool1(F.leaky_relu(self.enc1(x), 0.2))
        enc2 = self.pool2(F.leaky_relu(self.enc2(enc1), 0.2))
        enc3 = self.pool3(F.leaky_relu(self.enc3(enc2), 0.2))
        bn = self.bottleneck(enc3)
        dec3 = F.leaky_relu(self.dec3(self.up3(bn)), 0.2)
        dec2 = F.leaky_relu(self.dec2(self.up2(dec3)), 0.2)
        dec1 = F.leaky_relu(self.dec1(self.up1(dec2)), 0.2)
        out = self.output_conv(dec1)
        out = self._check_and_crop(out)
        return out


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    print("=" * 70)
    print("       NoSkipDenoiseNetMono 测试报告")
    print("=" * 70)

    model = NoSkipDenoiseNetMono(inchannels=1, outchannels=1, channels=16)
    total_params, trainable_params = count_parameters(model)
    model_size_kb = total_params * 4 / 1024
    size_str = f'{model_size_kb / 1024:.2f} MB' if model_size_kb >= 1024 else f'{model_size_kb:.2f} KB'

    print(f"  参数量:   {total_params:,d}")
    print(f"  可训练:   {trainable_params:,d}")
    print(f"  模型大小: {size_str} (float32)")

    input_shapes = {
        '256x256 (训练)': (1, 1, 256, 256),
        '1280x720 (推理)': (1, 1, 720, 1280),
    }

    print(f"\n  不同输入尺寸指标:")
    for shape_name, shape in input_shapes.items():
        flops_info = calculate_flops(model, input_shape=shape)
        if flops_info:
            print(f"    {shape_name}: FLOPs={flops_info['flops_str']}, MACs={flops_info['macs_str']}")
        x = torch.randn(*shape)
        with torch.no_grad():
            y = model(x)
        print(f"    输入: {x.shape} → 输出: {y.shape}")
        assert x.shape == y.shape, f"输入输出 shape 不一致: {x.shape} vs {y.shape}"

    print(f"\n  ✓ 所有测试通过")
    print("=" * 70)
```

- [ ] **Step 2: 运行自测，确认指标与形状**

Run: `/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python led/archs/no_skip_denoise_mono_arch.py`
Expected: 打印参数量 ~144k、FLOPs/MACs、输入输出 shape 一致

- [ ] **Step 3: 提交**

```bash
git add led/archs/no_skip_denoise_mono_arch.py
git commit -m "feat: 添加 NoSkipDenoiseNetMono 单通道 Bayer mosaic 去噪网络"
```

---

### Task 2: 数据预处理脚本

**Files:**
- Create: `scripts/data_preparation/extract_bayer_mono_subimages.py`
- Create: `scripts/data_preparation/bayer_mono_to_npy.py`
- Create: `quick_op/preprocess_mono.sh`

- [ ] **Step 1: 创建 extract_bayer_mono_subimages.py**

参考 `extract_bayer_subimages_with_metadata.py`，关键差异：不调用 `pack_raw_bayer`，直接存 mosaic。

```python
# scripts/data_preparation/extract_bayer_mono_subimages.py
"""
从 RAW 图像中提取 1 通道 Bayer mosaic 子图
与 extract_bayer_subimages_with_metadata.py 的区别:
- 不调用 pack_raw_bayer，直接保留原始 mosaic [1, H, W]
- 保留 raw_pattern 到 npz（训练时 pack 需要）
- 滑窗起点强制偶数（保护 Bayer 模式对齐）
"""

from multiprocessing import Pool
import numpy as np
import os
from os import path as osp
from tqdm import tqdm
import rawpy
from glob import glob
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, help='Path to the dataset.')
    parser.add_argument('--save-path', type=str, help='Path to save the dataset.')
    parser.add_argument('--suffix', type=str, help='The postfix of the data.')
    parser.add_argument('--crop-size', default=512, type=int, help='Cropped image size (must be even).')
    parser.add_argument('--step', default=512, type=int, help='Step while cropping.')
    parser.add_argument('--thresh-size', default=512, type=int, help='Minimum size.')
    parser.add_argument('--n-thread', default=4, type=int, help='Thread num for processing.')
    args = parser.parse_args()

    opt = {
        'n_thread': args.n_thread,
        'input_folder': args.data_path,
        'save_folder': args.save_path,
        'crop_size': args.crop_size,
        'step': args.step,
        'thresh_size': args.thresh_size,
        'suffix': args.suffix if args.suffix.startswith('.') else '.' + args.suffix,
    }
    extract_subimages(opt)


def readimg(path):
    """读取 RAW 图像，返回 1 通道 mosaic + 元数据"""
    raw = rawpy.imread(path)
    if raw.raw_type == rawpy.RawType.Stack:
        return None, None
    raw_vis = raw.raw_image_visible.copy()
    raw_pattern = raw.raw_pattern
    wb = np.array(raw.camera_whitebalance).copy()
    wb /= wb[1]
    cam2rgb = np.array(raw.rgb_camera_matrix[:3, :3]).copy()
    black_level = np.array(raw.black_level_per_channel).reshape(4, 1, 1)
    if raw.camera_white_level_per_channel is not None:
        white_level = np.array(raw.camera_white_level_per_channel)
    else:
        white_level = np.array(raw.white_level)
    if white_level.size == 1:
        white_level = white_level.repeat(4, 0)
    white_level = white_level.reshape(4, 1, 1)
    raw.close()

    # 确保 H, W 为偶数（Bayer 模式需要 2x2 对齐）
    H, W = raw_vis.shape
    if H % 2 == 1:
        H -= 1
    if W % 2 == 1:
        W -= 1
    raw_vis = raw_vis[:H, :W]

    # 保存为 [1, H, W] uint16
    mosaic = raw_vis[np.newaxis, :, :].astype(np.uint16)

    return mosaic, (wb, cam2rgb, black_level, white_level, raw_pattern)


def cvt_metadata(metadata):
    return {
        'wb': metadata[0],
        'ccm': metadata[1],
        'black_level': metadata[2],
        'white_level': metadata[3],
        'raw_pattern': metadata[4],
    }


def worker(path, opt):
    crop_size = opt['crop_size']
    step = opt['step']
    assert step % 2 == 0 and crop_size % 2 == 0
    thresh_size = opt['thresh_size']
    img_name, extension = osp.splitext(osp.basename(path))

    mosaic, metadata = readimg(path)
    if mosaic is None:
        return f'Processing {img_name} failed!'

    _, h, w = mosaic.shape

    h_space = np.arange(0, h - crop_size + 1, step)
    if h - (h_space[-1] + crop_size) > thresh_size:
        h_space = np.append(h_space, h - crop_size)
    w_space = np.arange(0, w - crop_size + 1, step)
    if w - (w_space[-1] + crop_size) > thresh_size:
        w_space = np.append(w_space, w - crop_size)

    # 强制起点为偶数（保护 Bayer 2x2 对齐）
    h_space = (h_space // 2) * 2
    w_space = (w_space // 2) * 2

    index = 0
    for x in h_space:
        for y in w_space:
            index += 1
            cropped = mosaic[:, x:x + crop_size, y:y + crop_size]
            cropped = np.ascontiguousarray(cropped)
            np.savez(
                osp.join(opt['save_folder'], f'{img_name}_s{index:03d}{extension}'),
                im=cropped,
                **cvt_metadata(metadata)
            )
    return f'Processing {img_name} ...'


def extract_subimages(opt):
    input_folder = opt['input_folder']
    save_folder = opt['save_folder']
    suffix = opt['suffix']
    if not osp.exists(save_folder):
        os.makedirs(save_folder)
        print(f'mkdir {save_folder} ...')

    img_list = list(sorted(glob(f'{input_folder}/*{suffix}')))
    print(f'Found {len(img_list)} images')

    pbar = tqdm(total=len(img_list), unit='image', desc='Extract')
    pool = Pool(opt['n_thread'])
    for path in img_list:
        pool.apply_async(worker, args=(path, opt), callback=lambda arg: pbar.update(1))
    pool.close()
    pool.join()
    pbar.close()
    print('All processes done.')


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: 创建 bayer_mono_to_npy.py**

```python
# scripts/data_preparation/bayer_mono_to_npy.py
"""
将 RAW 图像转换为 1 通道 Bayer mosaic npz（全图，不裁剪）
与 bayer_to_npy.py 的区别:
- 不调用 pack_raw_bayer，直接保存 [1, H, W] mosaic
- 保留 raw_pattern 到 npz
"""

import numpy as np
import os
from multiprocessing import Pool
from os import path as osp
from tqdm import tqdm
import rawpy
from glob import glob
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, help='Path to the dataset root (contains long/ and short/).')
    parser.add_argument('--save-path', type=str, help='Path to save the dataset.')
    parser.add_argument('--suffix', type=str, help='The postfix of the data.')
    parser.add_argument('--n-thread', default=4, type=int, help='Thread num for processing.')
    args = parser.parse_args()

    opt = {
        'n_thread': args.n_thread,
        'input_folder': args.data_path,
        'save_folder': args.save_path,
        'child_folder': ['long', 'short'],
        'suffix': args.suffix if args.suffix.startswith('.') else '.' + args.suffix,
    }
    bayer_mono_to_npy(opt)


def readimg(path):
    raw = rawpy.imread(path)
    raw_vis = raw.raw_image_visible.copy()
    raw_pattern = raw.raw_pattern
    wb = np.array(raw.camera_whitebalance).copy()
    wb /= wb[1]
    cam2rgb = np.array(raw.rgb_camera_matrix[:3, :3]).copy()
    black_level = np.array(raw.black_level_per_channel).reshape(4, 1, 1)
    if raw.camera_white_level_per_channel is not None:
        white_level = np.array(raw.camera_white_level_per_channel)
    else:
        white_level = np.array(raw.white_level)
    if white_level.size == 1:
        white_level = white_level.repeat(4)
    white_level = white_level.reshape(4, 1, 1)
    raw.close()

    H, W = raw_vis.shape
    if H % 2 == 1:
        H -= 1
    if W % 2 == 1:
        W -= 1
    raw_vis = raw_vis[:H, :W]

    mosaic = raw_vis[np.newaxis, :, :].astype(np.uint16)
    return mosaic, wb, cam2rgb, black_level, white_level, raw_pattern


def cvt_metadata(metadata):
    return {
        'wb': metadata[1],
        'ccm': metadata[2],
        'black_level': metadata[3],
        'white_level': metadata[4],
        'raw_pattern': metadata[5],
    }


def worker(path, opt, save_folder):
    img_name, extension = osp.splitext(osp.basename(path))
    img, *metadata = readimg(path)
    np.savez(
        osp.join(save_folder, f'{img_name}{extension}'),
        im=img,
        **cvt_metadata([path] + metadata)
    )
    return f'Processing {img_name} ...'


def bayer_mono_to_npy(opt):
    for child in opt['child_folder']:
        input_folder = osp.join(opt['input_folder'], child)
        save_folder = osp.join(opt['save_folder'], child)
        suffix = opt['suffix']
        if not osp.exists(save_folder):
            os.makedirs(save_folder)
            print(f'mkdir {save_folder} ...')

        img_list = glob(f'{input_folder}/*{suffix}')
        print(f'Found {len(img_list)} images in {child}')

        pbar = tqdm(total=len(img_list), unit='image', desc='Extract')
        pool = Pool(opt['n_thread'])
        for path in img_list:
            pool.apply_async(worker, args=(path, opt, save_folder), callback=lambda arg: pbar.update(1))
        pool.close()
        pool.join()
        pbar.close()
    print('All processes done.')


if __name__ == '__main__':
    main()
```

- [ ] **Step 3: 创建 quick_op/preprocess_mono.sh**

```bash
#!/bin/bash
# 单通道 Bayer mosaic 数据预处理脚本

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python
SCRIPT_FULL=scripts/data_preparation/bayer_mono_to_npy.py
SCRIPT_EXTRACT=scripts/data_preparation/extract_bayer_mono_subimages.py

DATA_PATH_ROOT=/home/shared_files/datasets/led/Sony/Sony/
DATA_PATH_LONG=/home/shared_files/datasets/led/Sony/Sony/long/
CROP_SIZE=512
STEP=512
SUFFIX=.ARW
N_THREAD=8

SAVE_FULL=/home/shared_files/datasets/led/Sony/Sony_npy_mono/
SAVE_PATCHES=/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_mono_${CROP_SIZE}_${STEP}

echo "=============================================="
echo "开始数据预处理...（全图 - 验证集）"
echo "输入目录: $DATA_PATH_ROOT"
echo "输出目录: $SAVE_FULL"
echo "=============================================="
$PYTHON $SCRIPT_FULL \
    --data-path $DATA_PATH_ROOT \
    --save-path $SAVE_FULL \
    --suffix $SUFFIX \
    --n-thread $N_THREAD

echo "=============================================="
echo "开始数据预处理...（训练 patches）"
echo "输入目录: $DATA_PATH_LONG"
echo "输出目录: $SAVE_PATCHES"
echo "切块大小: ${CROP_SIZE}x${CROP_SIZE}"
echo "切块步长: $STEP"
echo "=============================================="
$PYTHON $SCRIPT_EXTRACT \
    --data-path $DATA_PATH_LONG \
    --save-path $SAVE_PATCHES \
    --suffix $SUFFIX \
    --crop-size $CROP_SIZE \
    --step $STEP \
    --n-thread $N_THREAD

echo "预处理完成！"
echo "训练 patches 数量: $(find $SAVE_PATCHES -type f -name '*.npz' | wc -l)"
```

- [ ] **Step 4: 提交**

```bash
git add scripts/data_preparation/extract_bayer_mono_subimages.py scripts/data_preparation/bayer_mono_to_npy.py quick_op/preprocess_mono.sh
git commit -m "feat: 添加单通道 Bayer mosaic 数据预处理脚本"
```

---

### Task 3: RAWGTMonoDataset

**Files:**
- Create: `led/data/raw_gt_mono_dataset.py`

- [ ] **Step 1: 创建 dataset 文件**

```python
# led/data/raw_gt_mono_dataset.py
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

    npz 必含:
        im=[1,H,W] uint16,
        raw_pattern=[2,2] int,
        black_level=[4,1,1] float, white_level=[4,1,1] float,
        wb=[4] float, ccm=[3,3] float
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
            osp.join(self.root_folder, f'*.{self.postfix}' if self.postfix is not None else '*'))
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
            im = np.ascontiguousarray(meta['im'].copy().astype('float32'))  # [1,H,W]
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
            if H % 2 == 1: H -= 1
            if W % 2 == 1: W -= 1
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
            im, black_level, white_level, wb, ccm, raw_pattern = self.depack_meta(data_path, self.postfix, True)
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
```

- [ ] **Step 2: 验证 dataset 类被注册**

Run:
```bash
/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python -c "
from led.data import build_dataset
from led.utils.registry import DATASET_REGISTRY
print('RAWGTMonoDataset' in DATASET_REGISTRY._obj_map)
"
```
Expected: `True`

- [ ] **Step 3: 提交**

```bash
git add led/data/raw_gt_mono_dataset.py
git commit -m "feat: 添加 RAWGTMonoDataset 单通道 Bayer mosaic 数据集"
```

---

### Task 4: RAWImageDenoisingModelMono

**Files:**
- Create: `led/models/raw_image_denoising_model_mono.py`

**实现要点（与 spec 第 6 节的修正）：**
父类 `RAWImageDenoisingModel.optimize_parameters` (raw_image_denoising_model.py:137-150) 才是真正做 `(gt - black_level)/scale` 归一化 + `noise_g()` 加噪的地方。Mono 子类需要 override 这个方法，在 `noise_g()` 调用前后做 1ch↔4ch pack/unpack。验证集走 `feed_data → test`，在 `feed_data` 中做归一化（pack→减黑电平/除 scale→unpack）。

- [ ] **Step 1: 创建 model 文件**

```python
# led/models/raw_image_denoising_model_mono.py
"""
单通道 Bayer Mosaic 去噪模型
继承 RAWImageDenoisingModel，在 noise_g 调用前后做 1ch↔4ch pack/unpack
"""

from collections import OrderedDict
import torch
import numpy as np

from led.models.raw_image_denoising_model import RAWImageDenoisingModel
from led.archs.repnr_utils import RepNRBase
from led.utils.registry import MODEL_REGISTRY


def pack_raw_bayer_torch(mono, raw_pattern):
    """[B, 1, H, W] + raw_pattern[2,2] → [B, 4, H/2, W/2]，按 RGBG 顺序。

    raw_pattern: tensor 或 ndarray，2x2 矩阵，元素是 0=R, 1=G1, 2=B, 3=G2
    返回顺序: (R, G1, B, G2)
    """
    if isinstance(raw_pattern, torch.Tensor):
        rp = raw_pattern.cpu().numpy()
    else:
        rp = raw_pattern

    R  = np.argwhere(rp == 0)[0]   # (i, j)
    G1 = np.argwhere(rp == 1)[0]
    B  = np.argwhere(rp == 2)[0]
    G2 = np.argwhere(rp == 3)[0]

    return torch.stack([
        mono[:, 0, R[0]::2,  R[1]::2 ],
        mono[:, 0, G1[0]::2, G1[1]::2],
        mono[:, 0, B[0]::2,  B[1]::2 ],
        mono[:, 0, G2[0]::2, G2[1]::2],
    ], dim=1)  # [B, 4, H/2, W/2]


def unpack_raw_bayer_torch(packed, raw_pattern):
    """[B, 4, H/2, W/2] → [B, 1, H, W]，pack 的逆操作。"""
    if isinstance(raw_pattern, torch.Tensor):
        rp = raw_pattern.cpu().numpy()
    else:
        rp = raw_pattern

    B_, _, h, w = packed.shape
    out = packed.new_zeros(B_, 1, h * 2, w * 2)
    positions = [tuple(np.argwhere(rp == i)[0]) for i in range(4)]
    for c, (i, j) in enumerate(positions):
        out[:, 0, i::2, j::2] = packed[:, c]
    return out


@MODEL_REGISTRY.register()
class RAWImageDenoisingModelMono(RAWImageDenoisingModel):
    """单通道 Bayer mosaic 去噪模型

    数据流（训练）:
        feed_data:  data[lq/gt] → self.lq/gt [B,1,H,W] raw值域
        optimize:   self.gt → pack → noise_g → unpack → self.lq/gt [B,1,H,W] in [0,1]
                    self.output = net_g(self.lq)
                    L1Loss(output, gt)
    数据流（验证）:
        feed_data:  data[lq] → pack → (gt - bl)/scale 归一化 → unpack → self.lq [B,1,H,W] in [0,1]
        test:       self.output = net_g(self.lq)
    """

    def feed_data(self, data):
        # 父类: 把数据搬到 device
        super().feed_data(data)
        # raw_pattern: dataset 返回 [B, 2, 2]，同 batch 一致，取 [0]
        self.raw_pattern = data['raw_pattern'][0]

        # 验证阶段：dataset 没有 noise_g pipeline，需要在此完成归一化（pack→减黑电平/除 scale→unpack）
        # 训练阶段：归一化在 optimize_parameters 中走 pack→noise_g→unpack，feed_data 不动 lq/gt
        if not self.is_train:
            with torch.no_grad():
                gt_4ch = pack_raw_bayer_torch(self.gt, self.raw_pattern)
                lq_4ch = pack_raw_bayer_torch(self.lq, self.raw_pattern)
                scale = self.white_level - self.black_level
                gt_4ch = (gt_4ch - self.black_level) / scale
                lq_4ch = (lq_4ch - self.black_level) / scale
                self.gt = unpack_raw_bayer_torch(gt_4ch, self.raw_pattern)
                self.lq = unpack_raw_bayer_torch(lq_4ch, self.raw_pattern)

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()

        if hasattr(self, 'noise_g'):
            self.camera_id = torch.randint(0, len(self.noise_g), (1,)).item()
            with torch.no_grad():
                # 1ch → 4ch（用 raw 值域）
                gt_4ch = pack_raw_bayer_torch(self.gt, self.raw_pattern)

                # 父类逻辑: (gt - black_level) / scale 归一化
                scale = self.white_level - self.black_level
                gt_4ch = (gt_4ch - self.black_level) / scale

                # 加噪（返回 gt/lq 均 4ch、in [0,1]）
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
```

- [ ] **Step 2: 验证 pack/unpack 互逆**

Run:
```bash
/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python -c "
import torch, numpy as np
from led.models.raw_image_denoising_model_mono import pack_raw_bayer_torch, unpack_raw_bayer_torch
mono = torch.arange(2*1*8*8).float().reshape(2,1,8,8)
rp = np.array([[0,1],[3,2]])  # RGGB 之一
packed = pack_raw_bayer_torch(mono, rp)
back = unpack_raw_bayer_torch(packed, rp)
print('shapes:', mono.shape, packed.shape, back.shape)
print('roundtrip ok:', torch.equal(mono, back))
"
```
Expected: `shapes: torch.Size([2, 1, 8, 8]) torch.Size([2, 4, 4, 4]) torch.Size([2, 1, 8, 8])` 和 `roundtrip ok: True`

- [ ] **Step 3: 验证 model 注册**

Run:
```bash
/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python -c "
from led.models import MODEL_REGISTRY
import led.models.raw_image_denoising_model_mono
print('RAWImageDenoisingModelMono' in MODEL_REGISTRY._obj_map)
"
```
Expected: `True`

- [ ] **Step 4: 提交**

```bash
git add led/models/raw_image_denoising_model_mono.py
git commit -m "feat: 添加 RAWImageDenoisingModelMono 单通道训练模型"
```

---

### Task 5: 配置 YAML 文件

**Files:**
- Create: `options/base/network_g/no_skip_denoise_net_mono.yaml`
- Create: `options/base/dataset/pretrain/SID_raw_gt_mono.yaml`
- Create: `options/base/dataset/test/SID_SonyA7S2_val_split_mono.yaml`
- Create: `options/base/pretrain/no_skip_denoise_net_mono.yaml`
- Create: `options/LED/pretrain/NoSkipDenoiseNetMono_Pretrain.yaml`
- Create: `quick_op/pretrain_mono.sh`

- [ ] **Step 1: 创建网络 yaml**

```yaml
# options/base/network_g/no_skip_denoise_net_mono.yaml
# NoSkipDenoiseNetMono 网络配置
# 单通道 Bayer mosaic 输入/输出
# 参数量: ~144.3k (channels=16)

network_g:
  type: NoSkipDenoiseNetMono
  inchannels: 1
  outchannels: 1
  channels: 16
```

- [ ] **Step 2: 创建训练集 yaml**

```yaml
# options/base/dataset/pretrain/SID_raw_gt_mono.yaml
# 单通道 Bayer mosaic 数据集配置

datasets:
  train:
    name: RAWGT_Mono
    type: RAWGTMonoDataset
    dataroot: /home/lizhengwu/desktop/LED/datasets/ICCV23-LED/Sony_train_long_patches_mono_512_512
    postfix: npz

    zero_clip: false
    ratio_range: [100, 300]
    use_patches: true

    use_hflip: true
    use_rot: true

    crop_size: 256
    load_in_mem: false
```

- [ ] **Step 3: 创建验证集 yaml**

```yaml
# options/base/dataset/test/SID_SonyA7S2_val_split_mono.yaml
# 单通道 Bayer mosaic 验证集配置

datasets:
  val:
    name: RAWGT_Mono_Val
    type: RAWGTMonoDataset
    dataroot: /home/shared_files/datasets/led/Sony/Sony_npy_mono/short
    postfix: npz

    zero_clip: false
    ratio_range: [100, 300]
    use_patches: false

    use_hflip: false
    use_rot: false

    crop_size: ~
    load_in_mem: false
```

- [ ] **Step 4: 创建训练策略 yaml**

```yaml
# options/base/pretrain/no_skip_denoise_net_mono.yaml
# NoSkipDenoiseNetMono 训练策略
# 与 NoSkipDenoiseNetV2 一致

datasets:
  train:
    num_worker_per_gpu: 8
    batch_size_per_gpu: 16
    dataset_enlarge_ratio: 1
    prefetch_mode: ~

train:
  optim_g:
    type: Adam
    lr: !!float 8e-4
    weight_decay: 0
    betas: [0.9, 0.999]

  scheduler:
    type: HandieLR
    milestones: [15000, 30000]
    lrs: [4.0e-4, 1.0e-4]

  total_iter: 40000
  warmup_iter: 500

  pixel_opt:
    type: L1Loss
    loss_weight: 1.0
    reduction: mean
```

- [ ] **Step 5: 创建主 yaml**

```yaml
# options/LED/pretrain/NoSkipDenoiseNetMono_Pretrain.yaml
# NoSkipDenoiseNetMono 单通道 Bayer mosaic 去噪预训练配置

base:
- options/base/dataset/pretrain/SID_raw_gt_mono.yaml
- options/base/dataset/test/SID_SonyA7S2_val_split_mono.yaml
- options/base/network_g/no_skip_denoise_net_mono.yaml
- options/base/noise_g/noise_g_virtual.yaml
- options/base/pretrain/no_skip_denoise_net_mono.yaml
- options/base/val_and_logger_no_skip.yaml

name: NoSkipDenoiseNetMono_Pretrain_16_40k_100-300_crop256
model_type: RAWImageDenoisingModelMono
scale: 1
num_gpu: 1
manual_seed: 2022

path:
  pretrain_network_g: ~
  predefined_noise_g: /home/shared_files/model_weights/led/VirtualNoisyPairGenerator_ELD_ptrqc_5VirtualCameras.pth
  strict_load_g: true
  resume_state: ~
  CRF: datasets/EMoR

val:
  illumination_correct: true
```

- [ ] **Step 6: 创建训练启动脚本**

```bash
#!/bin/bash
# NoSkipDenoiseNetMono 单通道 Bayer mosaic 去噪训练

PYTHON=/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python
CONFIG=options/LED/pretrain/NoSkipDenoiseNetMono_Pretrain.yaml

echo "=============================================="
echo "NoSkipDenoiseNetMono 预训练"
echo "配置: $CONFIG"
echo "=============================================="

$PYTHON led/train.py -opt $CONFIG --auto_resume
```

- [ ] **Step 7: 提交**

```bash
git add options/base/network_g/no_skip_denoise_net_mono.yaml \
        options/base/dataset/pretrain/SID_raw_gt_mono.yaml \
        options/base/dataset/test/SID_SonyA7S2_val_split_mono.yaml \
        options/base/pretrain/no_skip_denoise_net_mono.yaml \
        options/LED/pretrain/NoSkipDenoiseNetMono_Pretrain.yaml \
        quick_op/pretrain_mono.sh
git commit -m "feat: 添加 NoSkipDenoiseNetMono 训练配置与启动脚本"
```

---

### Task 6: 端到端 smoke test

**Files:** 无新增。用临时合成 npz + 极少 iter 验证整条 pipeline 不崩。

- [ ] **Step 1: 生成 1 通道 mosaic 合成 npz**

Run:
```bash
/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python -c "
import numpy as np, os
os.makedirs('/tmp/mono_smoke', exist_ok=True)
H = W = 512
np.random.seed(0)
im = np.random.randint(0, 16000, (1, H, W), dtype=np.uint16)
np.savez('/tmp/mono_smoke/synth_s001.ARW.npz',
    im=im,
    raw_pattern=np.array([[0,1],[3,2]], dtype='int64'),
    black_level=np.full((4,1,1), 512, dtype='float32'),
    white_level=np.full((4,1,1), 16383, dtype='float32'),
    wb=np.array([2.0,1.0,1.5,1.0], dtype='float32'),
    ccm=np.eye(3, dtype='float32'),
)
print('synth ok')
"
```

- [ ] **Step 2: 用 Dataset 加载并打印形状**

Run:
```bash
/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python -c "
from led.data.raw_gt_mono_dataset import RAWGTMonoDataset
ds = RAWGTMonoDataset({'dataroot':'/tmp/mono_smoke','postfix':'npz','crop_size':256,'phase':'train','ratio_range':[100,300],'zero_clip':False})
sample = ds[0]
for k,v in sample.items():
    try: print(k, v.shape if hasattr(v,'shape') else v)
    except: print(k, type(v))
"
```
Expected: `lq torch.Size([1, 256, 256])`、`gt torch.Size([1, 256, 256])`、`raw_pattern torch.Size([2, 2])` 等

- [ ] **Step 3: 跑 2 iter 训练**

写入 `/tmp/mono_smoke/test.yaml`（内容见 spec/plan，复用 base/network_g/no_skip_denoise_net_mono.yaml + base/noise_g/noise_g_virtual.yaml；total_iter=2），运行：

```bash
/home/lizhengwu/miniconda3/envs/LED-ICCV23/bin/python led/train.py -opt /tmp/mono_smoke/test.yaml 2>&1 | tail -30
```
Expected: 看到 `iter: [1/2]` 和 `iter: [2/2]` 的 loss 输出，无 traceback

- [ ] **Step 4: 清理临时目录**

执行 cleanup（在 smoke test 通过后）

---

## 自审清单

1. **Spec coverage**:
   - § 1 目标 → 全部任务集合覆盖
   - § 2 数据流 → Task 1-4 覆盖
   - § 3 网络 → Task 1
   - § 4 预处理 → Task 2
   - § 5 Dataset → Task 3
   - § 6 Model → Task 4
   - § 7 YAML → Task 5
   - § 8 训练脚本 → Task 5 Step 6
   - § 9 交付清单 12 项 → Task 1-5 全覆盖
   - § 10 风险 → Task 4 实现要点中已纠正 spec 6 节简写
2. **Placeholder 扫描**: 无 TBD/TODO；所有代码段完整可复制运行
3. **类型一致性**: pack/unpack 签名一致；raw_pattern 全链路统一为 `[2,2] int64`
