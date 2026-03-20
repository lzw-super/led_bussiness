"""
RAW Image Pair Visualization Tool
Visualize short exposure (low-quality) and long exposure (high-quality) RAW image pairs from SID/Sony dataset
"""
import os
import argparse
import rawpy
import numpy as np
import cv2
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from tqdm import tqdm


plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


def read_raw_to_rgb(raw_path, target_size=None):
    """
    Read RAW file and convert to RGB image

    Args:
        raw_path: Path to RAW file
        target_size: Optional, target size (H, W) for resizing

    Returns:
        RGB image (numpy array, uint8, 0-255)
    """
    raw = rawpy.imread(raw_path)

    rgb = raw.postprocess(
        use_camera_wb=True,
        half_size=False,
        no_auto_bright=False,
        output_bps=8
    )

    raw.close()

    rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if target_size is not None:
        rgb = cv2.resize(rgb, (target_size[1], target_size[0]))

    return rgb


def calculate_ratio(short_path, long_path):
    """
    Calculate the ratio (gain) between short and long exposure

    Parse exposure time and ISO from filename
    Format example: 10003_00_0.04s.ARW -> exposure time 0.04 seconds
    """
    short_name = os.path.basename(short_path)
    long_name = os.path.basename(long_path)

    def extract_exposure_time(filename):
        """Extract exposure time (seconds) from filename"""
        try:
            parts = filename.split('_')
            time_part = parts[-1].replace('s.ARW', '').replace('s.png', '')
            return float(time_part)
        except:
            return None

    short_exp = extract_exposure_time(short_name)
    long_exp = extract_exposure_time(long_name)

    try:
        raw_short = rawpy.imread(short_path)
        raw_long = rawpy.imread(long_path)
        iso_short = raw_short.metadata.iso
        iso_long = raw_long.metadata.iso
        raw_short.close()
        raw_long.close()
    except:
        iso_short = iso_long = 200

    if short_exp and long_exp and short_exp > 0:
        ratio = (iso_long * long_exp) / (iso_short * short_exp)
    else:
        ratio = None

    return ratio, short_exp, long_exp, iso_short, iso_long


def visualize_pair(short_path, long_path, pair_idx, save_path=None, show=True):
    """
    Visualize a single image pair

    Args:
        short_path: Path to short exposure RAW (input/low-quality)
        long_path: Path to long exposure RAW (GT/high-quality)
        pair_idx: Image pair index
        save_path: Optional, save path
        show: Whether to display the image

    Returns:
        Visualization image (numpy array)
    """
    print(f"Processing image pair {pair_idx}...")
    print(f"  Short exposure: {os.path.basename(short_path)}")
    print(f"  Long exposure: {os.path.basename(long_path)}")

    img_short = read_raw_to_rgb(short_path)
    img_long = read_raw_to_rgb(long_path)

    h, w = img_short.shape[:2]

    ratio, short_exp, long_exp, iso_short, iso_long = calculate_ratio(short_path, long_path)

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[4, 1])

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(img_short, cv2.COLOR_BGR2RGB))
    ax1.set_title('Short Exposure (Input)', fontsize=14, fontweight='bold')
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(img_long, cv2.COLOR_BGR2RGB))
    ax2.set_title('Long Exposure (GT)', fontsize=14, fontweight='bold')
    ax2.axis('off')

    ax3 = fig.add_subplot(gs[0, 2])
    comparison = np.hstack([img_short, img_long])
    ax3.imshow(cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB))
    ax3.set_title('Side by Side', fontsize=14, fontweight='bold')
    ax3.axis('off')

    ax4 = fig.add_subplot(gs[1, :])
    ax4.axis('off')

    info_text = f"""Image Pair #{pair_idx}
Short Exposure: {os.path.basename(short_path)}
  - Exposure Time: {short_exp:.4f}s, ISO: {iso_short}
Long Exposure: {os.path.basename(long_path)}
  - Exposure Time: {long_exp:.2f}s, ISO: {iso_long}
Calculated Ratio: {ratio:.2f}x
Image Size: {h} x {w}
    """

    ax4.text(0.1, 0.5, info_text, fontsize=11, verticalalignment='center',
             family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    fig.canvas.draw()
    vis_img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    vis_img = vis_img.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
        print(f"  Saved: {save_path}")

    if show:
        plt.show()

    plt.close()

    return vis_img


def parse_list_file(list_file_path, base_path):
    """
    Parse image pair list file

    Format example:
        ./Sony/short/10003_00_0.04s.ARW ./Sony/long/10003_00_10s.ARW ISO200 F9

    Returns:
        list of dict with paths and metadata
    """
    pairs = []

    with open(list_file_path, 'r') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) >= 2:
            short_rel = parts[0].replace('./Sony/', '')
            long_rel = parts[1].replace('./Sony/', '')

            short_path = os.path.join(base_path, short_rel)
            long_path = os.path.join(base_path, long_rel)

            iso = parts[2] if len(parts) > 2 else 'Unknown'
            aperture = parts[3] if len(parts) > 3 else 'Unknown'

            pairs.append({
                'short_path': short_path,
                'long_path': long_path,
                'short_rel': short_rel,
                'long_rel': long_rel,
                'iso': iso,
                'aperture': aperture
            })

    return pairs


def main():
    parser = argparse.ArgumentParser(
        description='Visualize RAW image pairs (short exposure vs long exposure)'
    )
    parser.add_argument(
        '--list_file',
        type=str,
        default='datasets/ICCV23-LED/Sony_test_list.txt',
        help='Path to image pair list file'
    )
    parser.add_argument(
        '--base_path',
        type=str,
        default='datasets/ICCV23-LED/Sony',
        help='Base path for dataset (for resolving relative paths)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='visualizations/raw_pairs',
        help='Output directory for visualizations'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=None,
        help='Number of samples to process (default: all)'
    )
    parser.add_argument(
        '--show',
        action='store_true',
        help='Show images (default: save only)'
    )
    parser.add_argument(
        '--specific_idx',
        type=int,
        default=None,
        help='Process only specific image pair index (for single view)'
    )

    args = parser.parse_args()

    print(f"Parsing list file: {args.list_file}")
    pairs = parse_list_file(args.list_file, args.base_path)
    print(f"Found {len(pairs)} image pairs\n")

    if args.specific_idx is not None:
        if 0 <= args.specific_idx < len(pairs):
            pairs = [pairs[args.specific_idx]]
        else:
            print(f"Error: Index {args.specific_idx} out of range (0-{len(pairs)-1})")
            return
    elif args.num_samples is not None:
        pairs = pairs[:args.num_samples]

    print(f"Will process {len(pairs)} image pairs\n")

    for idx, pair_info in enumerate(tqdm(pairs, desc="Visualization Progress")):
        short_path = pair_info['short_path']
        long_path = pair_info['long_path']

        if not os.path.exists(short_path):
            print(f"Warning: File not found - {short_path}")
            continue
        if not os.path.exists(long_path):
            print(f"Warning: File not found - {long_path}")
            continue

        pair_name = f"pair_{idx:04d}_{os.path.basename(short_path).replace('.ARW', '')}"
        save_path = os.path.join(args.output_dir, f"{pair_name}.png")

        try:
            visualize_pair(
                short_path,
                long_path,
                idx,
                save_path=save_path,
                show=args.show
            )
        except Exception as e:
            print(f"Error processing image pair {idx}: {e}")
            continue

    print(f"\nDone! Visualization results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
