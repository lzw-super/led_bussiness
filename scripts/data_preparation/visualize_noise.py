"""
Noise visualization - Compare GT RGB and Noisy RGB

Usage:
    python scripts/data_preparation/visualize_noise.py \
        --data_path /home/shared_files/datasets/led/Sony/Sony/short/ \
        --noise_config options/base/noise_g/noise_g_virtual_extreme_lowlight.yaml \
        --ratio 100 \
        --num_samples 5 \
        --save_path ./noise_vis/
"""

import argparse
import os
import sys
import glob
import random
import yaml
import numpy as np
import torch
import cv2
import rawpy
import matplotlib.pyplot as plt
from os import path as osp

sys.path.insert(0, osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))

from led.data.noise_utils.noise_generator import VirtualNoisyPairGenerator
from led.data.raw_utils import pack_raw_bayer, depack_raw_bayer


def load_noise_generator(noise_config_path, device='cuda'):
    """Load noise generator from config"""
    with open(noise_config_path, 'r') as f:
        noise_opt = yaml.safe_load(f)['noise_g']
    return VirtualNoisyPairGenerator(noise_opt, device=device)


def read_img(raw_path):
    """Read RAW image and extract metadata (same as image_process_sub.py)"""
    raw = rawpy.imread(raw_path)
    raw_vis = raw.raw_image_visible.copy()
    raw_pattern = raw.raw_pattern
    black_level = np.array(raw.black_level_per_channel, dtype=np.float32).reshape(1, 4, 1, 1)
    if raw.camera_white_level_per_channel is not None:
        white_level = np.array(raw.camera_white_level_per_channel, dtype=np.float32)
    else:
        white_level = np.array(raw.white_level, dtype=np.float32)
    if white_level.size == 1:
        white_level = white_level.repeat(4, 0)
    white_level = white_level.reshape(1, 4, 1, 1)
    raw_packed = torch.from_numpy(np.float32(pack_raw_bayer(raw_vis, raw_pattern))[np.newaxis]).contiguous()
    black_level = torch.from_numpy(black_level).contiguous()
    white_level = torch.from_numpy(white_level).contiguous()
    return raw, raw_pattern, raw_packed, black_level, white_level


def postprocess(raw, raw_pattern, im, bl, wl, output_bps=8):
    """Post-process to RGB (same as image_process_sub.py)"""
    im = im * (wl - bl) + bl
    im = im.numpy()[0]
    im = depack_raw_bayer(im, raw_pattern)
    H, W = im.shape
    raw.raw_image_visible[:H, :W] = im
    rgb = raw.postprocess(use_camera_wb=True, half_size=False, no_auto_bright=True, output_bps=output_bps)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return rgb


def save_comparison(gt_rgb, noisy_rgb, ratio, save_path, noise_info):
    """Save comparison: GT RGB | Noisy RGB | Difference"""
    # Convert BGR to RGB for matplotlib
    gt_rgb_show = cv2.cvtColor(gt_rgb, cv2.COLOR_BGR2RGB)
    noisy_rgb_show = cv2.cvtColor(noisy_rgb, cv2.COLOR_BGR2RGB)

    # Difference
    diff = cv2.absdiff(gt_rgb, noisy_rgb)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(gt_rgb_show)
    axes[0].set_title(f'GT (ratio={ratio})')
    axes[0].axis('off')

    axes[1].imshow(noisy_rgb_show)
    axes[1].set_title('Noisy')
    axes[1].axis('off')

    axes[2].imshow(diff_gray, cmap='hot')
    axes[2].set_title('Noise Diff')
    axes[2].axis('off')

    # Info
    params = noise_info.get('noise_params', {})
    k_val = params.get('shot', None)
    info_lines = [f"ratio={ratio}"]
    if k_val is not None:
        if hasattr(k_val, 'cpu'):
            k_val = k_val.cpu().numpy()
        if isinstance(k_val, np.ndarray):
            k_val = float(k_val.flat[0]) if k_val.size > 0 else 0
        info_lines.append(f"K={k_val:.2f}")

    plt.suptitle(' | '.join(info_lines), fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description='Noise visualization')
    parser.add_argument('--data_path', type=str,
                        default='/home/shared_files/datasets/led/Sony/Sony/short/')
    parser.add_argument('--noise_config', type=str,
                        default='options/base/noise_g/noise_g_virtual_extreme_lowlight.yaml')
    parser.add_argument('--ratio', type=float, default=100)
    parser.add_argument('--vcam_id', type=int, default=None)
    parser.add_argument('--num_samples', type=int, default=5)
    parser.add_argument('--save_path', type=str, default='./noise_vis/')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=None)

    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    os.makedirs(args.save_path, exist_ok=True)

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # Load noise generator
    noise_gen = load_noise_generator(args.noise_config, device=device)
    noise_name = osp.basename(args.noise_config).replace('.yaml', '')
    print(f"Config: {noise_name}")
    print(f"K range: {noise_gen.param_ranges['K']}")

    # Find RAW files
    raw_paths = glob.glob(osp.join(args.data_path, '*.ARW'))
    if len(raw_paths) == 0:
        raw_paths = glob.glob(osp.join(args.data_path, '*.arw'))

    if len(raw_paths) == 0:
        print(f"No RAW files found: {args.data_path}")
        return

    print(f"Found {len(raw_paths)} RAW files")

    # Select samples
    selected = random.sample(raw_paths, min(args.num_samples, len(raw_paths)))

    for idx, raw_path in enumerate(selected):
        file_name = osp.basename(raw_path).split('.')[0]
        print(f"\nProcessing {idx + 1}/{len(selected)}: {file_name}")

        # Read RAW (same as image_process_sub.py)
        raw, raw_pattern, im, bl, wl = read_img(raw_path)

        # Normalize
        im = (im - bl) / (wl - bl)

        # Apply ratio (digital gain to brighten)
        ratio = args.ratio
        im_ratio = (im * ratio).clip(max=torch.tensor(1.0))

        # Prepare for noise generator
        im_input = im_ratio.clone().to(device)
        bl_dev = bl.to(device)
        wl_dev = wl.to(device)

        # Compute scale for noise generator
        scale = (wl_dev - bl_dev) / wl_dev
        scale = scale.reshape(4, 1, 1)

        ratio_tensor = torch.tensor([ratio], device=device).float()

        # Virtual camera ID
        vcam_id = args.vcam_id
        if vcam_id is not None and vcam_id >= noise_gen.virtual_camera_count:
            vcam_id = random.randint(0, noise_gen.virtual_camera_count - 1)

        # Generate noisy image
        img_gt, img_lq, noise_info = noise_gen.forward(
            im_input, scale.squeeze(0), ratio_tensor, vcam_id=vcam_id
        )

        # Clip output
        img_gt = img_gt.clip(0, 1).cpu()
        img_lq = img_lq.clip(0, 1).cpu()

        # Postprocess GT
        raw.close()
        raw_gt = rawpy.imread(raw_path)
        gt_rgb = postprocess(raw_gt, raw_pattern, img_gt, bl, wl, output_bps=8)
        raw_gt.close()

        # Postprocess Noisy
        raw_noisy = rawpy.imread(raw_path)
        noisy_rgb = postprocess(raw_noisy, raw_pattern, img_lq, bl, wl, output_bps=8)
        raw_noisy.close()

        # Save comparison
        save_file = osp.join(args.save_path, f'{file_name}_ratio{int(args.ratio)}.png')
        save_comparison(gt_rgb, noisy_rgb, ratio, save_file, noise_info)

    print(f"\nDone! Results saved to: {args.save_path}")


if __name__ == '__main__':
    main()