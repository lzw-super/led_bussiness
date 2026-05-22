"""
从 RAW 图像提取 1 通道 Bayer mosaic 子图

与 extract_bayer_subimages_with_metadata.py 的区别:
- 不调用 pack_raw_bayer，直接保留 raw_vis 为 [1, H, W] uint16
- 保留 raw_pattern 到 npz（训练时 pack 需要）
- 滑窗起点强制偶数（保护 Bayer 2x2 模式对齐）

CLI:
    python extract_bayer_mono_subimages.py \
        --data-path  /path/to/raw_dir \
        --save-path  /path/to/out_dir \
        --suffix     .ARW \
        --crop-size  512 --step 512 --thresh-size 512 \
        --n-thread   8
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
    parser.add_argument('--crop-size', default=512, type=int,
                        help='Cropped patch size (must be even).')
    parser.add_argument('--step', default=512, type=int,
                        help='Sliding window step (must be even).')
    parser.add_argument('--thresh-size', default=512, type=int,
                        help='Minimum threshold size for residual patch.')
    parser.add_argument('--n-thread', default=4, type=int,
                        help='Thread num for processing.')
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
    """读取 RAW，返回 [1,H,W] uint16 mosaic + 元数据"""
    raw = rawpy.imread(path)
    if raw.raw_type == rawpy.RawType.Stack:
        return None, None
    raw_vis = raw.raw_image_visible.copy()
    raw_pattern = np.array(raw.raw_pattern, dtype='int64')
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

    H, W = raw_vis.shape
    if H % 2 == 1:
        H -= 1
    if W % 2 == 1:
        W -= 1
    raw_vis = raw_vis[:H, :W]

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
    save_folder = opt['save_folder']
    if not osp.exists(save_folder):
        os.makedirs(save_folder)
        print(f'mkdir {save_folder} ...')

    img_list = list(sorted(glob(f'{opt["input_folder"]}/*{opt["suffix"]}')))
    print(f'Found {len(img_list)} images')

    pbar = tqdm(total=len(img_list), unit='image', desc='Extract')
    pool = Pool(opt['n_thread'])
    for path in img_list:
        pool.apply_async(worker, args=(path, opt),
                         callback=lambda arg: pbar.update(1))
    pool.close()
    pool.join()
    pbar.close()
    print('All processes done.')


if __name__ == '__main__':
    main()
