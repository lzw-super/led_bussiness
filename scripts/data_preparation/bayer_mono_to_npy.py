"""
将 RAW 全图保存为 1 通道 Bayer mosaic npz（不裁剪）

与 bayer_to_npy.py 的区别:
- 不调用 pack_raw_bayer，直接保存 [1, H, W] mosaic
- 保留 raw_pattern 到 npz

CLI:
    python bayer_mono_to_npy.py \
        --data-path /path/to/dataset_root  # 内含 long/ short/
        --save-path /path/to/out_root \
        --suffix .ARW \
        --n-thread 8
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
    parser.add_argument('--data-path', type=str,
                        help='Path to the dataset root (contains long/ and short/).')
    parser.add_argument('--save-path', type=str, help='Path to save the dataset.')
    parser.add_argument('--suffix', type=str, help='The postfix of the data.')
    parser.add_argument('--n-thread', default=4, type=int)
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
    """读取 RAW，返回 [1,H,W] uint16 mosaic + 元数据"""
    raw = rawpy.imread(path)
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
        'wb': metadata[0],
        'ccm': metadata[1],
        'black_level': metadata[2],
        'white_level': metadata[3],
        'raw_pattern': metadata[4],
    }


def worker(path, opt, save_folder):
    img_name, extension = osp.splitext(osp.basename(path))
    img, *metadata = readimg(path)
    np.savez(
        osp.join(save_folder, f'{img_name}{extension}'),
        im=img,
        **cvt_metadata(metadata)
    )
    return f'Processing {img_name} ...'


def bayer_mono_to_npy(opt):
    for child in opt['child_folder']:
        input_folder = osp.join(opt['input_folder'], child)
        save_folder = osp.join(opt['save_folder'], child)
        if not osp.exists(save_folder):
            os.makedirs(save_folder)
            print(f'mkdir {save_folder} ...')

        img_list = glob(f'{input_folder}/*{opt["suffix"]}')
        print(f'Found {len(img_list)} images in {child}')

        pbar = tqdm(total=len(img_list), unit='image', desc='Extract')
        pool = Pool(opt['n_thread'])
        for path in img_list:
            pool.apply_async(worker, args=(path, opt, save_folder),
                             callback=lambda arg: pbar.update(1))
        pool.close()
        pool.join()
        pbar.close()
    print('All processes done.')


if __name__ == '__main__':
    main()
