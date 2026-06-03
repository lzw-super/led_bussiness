"""
可视化fewshot微调数据集
生成short/long图像对的RGB对比可视化图
"""

from led.data.raw_utils import metainfo, pack_raw_bayer, depack_raw_bayer
import rawpy
import numpy as np
import cv2
import os
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from tqdm import tqdm


def read_img(raw_path):
    """读取RAW图像并提取元数据"""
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
    raw_packed = np.float32(pack_raw_bayer(raw_vis, raw_pattern))[np.newaxis]
    return raw, raw_pattern, raw_packed, black_level, white_level


def postprocess(raw, raw_pattern, im, bl, wl, output_bps=16, use_camera_wb=True):
    """RAW图像后处理转换为RGB"""
    im = im * (wl - bl) + bl
    im = im[0] if isinstance(im, np.ndarray) else im.numpy()[0]
    im = depack_raw_bayer(im, raw_pattern)
    H, W = im.shape
    raw.raw_image_visible[:H, :W] = im.astype(np.uint16)
    rgb = raw.postprocess(use_camera_wb=use_camera_wb, half_size=False,
                         no_auto_bright=True, output_bps=output_bps)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return rgb


def calculate_ratio(short_path, long_path):
    """根据曝光信息计算ratio"""
    iso_short, exp_time_short = metainfo(short_path)
    iso_long, exp_time_long = metainfo(long_path)

    # 计算曝光比率
    exposure_ratio = (iso_long * exp_time_long) / (iso_short * exp_time_short)

    print(f"  Short: ISO={iso_short}, Exp={exp_time_short}s")
    print(f"  Long: ISO={iso_long}, Exp={exp_time_long}s")
    print(f"  Ratio: {exposure_ratio:.2f}")

    return exposure_ratio


def create_pair_visualization(short_rgb, long_rgb, short_path, long_path,
                              ratio, save_dir, filename):
    """创建short/long图像对的并排对比可视化"""

    # 转换为uint8用于显示
    def to_uint8(rgb):
        if rgb.dtype == np.uint16:
            return (rgb / 257).astype(np.uint8)
        return rgb

    short_display = to_uint8(short_rgb)
    long_display = to_uint8(long_rgb)

    # 创建对比图
    fig = plt.figure(figsize=(20, 8))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 0.4], width_ratios=[1, 1, 0.05])

    # 第一行：图像对比
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(short_display, cv2.COLOR_BGR2RGB))
    ax1.set_title(f'Short Exposure (Noisy)\n{os.path.basename(short_path)}',
                  fontsize=12, fontweight='bold')
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(long_display, cv2.COLOR_BGR2RGB))
    ax2.set_title(f'Long Exposure (Clean Reference)\n{os.path.basename(long_path)}',
                  fontsize=12, fontweight='bold')
    ax2.axis('off')

    # Difference map
    ax3 = fig.add_subplot(gs[0, 2])
    diff = cv2.absdiff(short_display, long_display)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    im = ax3.imshow(diff_gray, cmap='hot', aspect='auto')
    ax3.set_title('Noise Difference\n(Short vs Long)', fontsize=10, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    # 第二行：信息面板
    ax_info = fig.add_subplot(gs[1, :])
    ax_info.axis('off')

    # 显示元数据信息
    info_text = f"""
    Dataset Pair: {filename}
    ├── Short Exposure: {os.path.basename(short_path)}
    │   ISO: {metainfo(short_path)[0]}, Exposure Time: {metainfo(short_path)[1]}s
    ├── Long Exposure: {os.path.basename(long_path)}
    │   ISO: {metainfo(long_path)[0]}, Exposure Time: {metainfo(long_path)[1]}s
    └── Ratio: {ratio:.2f}x (Digital gain needed to match exposure)

    This pair will be used for LED finetuning:
    - Short image: Noisy input (with virtual camera noise)
    - Long image: Clean reference target
    """

    ax_info.text(0.05, 0.5, info_text, fontsize=10, family='monospace',
                verticalalignment='center', transform=ax_info.transAxes,
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))

    plt.tight_layout()
    plt.suptitle(f'LED Finetune Dataset Visualization',
                fontsize=16, fontweight='bold', y=0.98)

    # 保存
    vis_path = os.path.join(save_dir, f'{filename}_pair_comparison.png')
    plt.savefig(vis_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    return vis_path


def visualize_fewshot_dataset(txt_file, data_root, save_dir='inference/fewshot_visualization'):
    """
    可视化fewshot数据集的所有图像对

    Args:
        txt_file: 数据集txt文件路径
        data_root: 数据集根目录
        save_dir: 可视化结果保存目录
    """
    os.makedirs(save_dir, exist_ok=True)

    # 读取数据集文件
    with open(txt_file, 'r') as f:
        pairs = [line.strip().split() for line in f.readlines()]

    print(f"Found {len(pairs)} image pairs in {txt_file}")
    print(f"Saving visualization to {save_dir}")

    # 创建总览HTML
    html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>LED Finetune Dataset Visualization</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
        h1 { color: #333; }
        .pair { margin: 30px 0; background: white; padding: 20px; border-radius: 8px; }
        img { max-width: 100%; height: auto; border: 1px solid #ddd; }
        .info { color: #666; margin-top: 10px; }
    </style>
</head>
<body>
    <h1>LED Few-Shot Finetune Dataset Visualization</h1>
    <p>Total pairs: {num_pairs}</p>
"""

    for idx, (short_rel, long_rel) in tqdm(enumerate(pairs), total=len(pairs), desc="Processing pairs"):
        short_path = os.path.join(data_root, short_rel)
        long_path = os.path.join(data_root, long_rel)

        filename = f"pair_{idx:02d}_{os.path.basename(short_path).split('.')[0]}"

        print(f"\n[{idx+1}/{len(pairs)}] Processing: {short_rel} <-> {long_rel}")

        # 检查文件存在性
        if not os.path.exists(short_path):
            print(f"  [Warning] Short file not found: {short_path}")
            continue
        if not os.path.exists(long_path):
            print(f"  [Warning] Long file not found: {long_path}")
            continue

        # 计算ratio
        ratio = calculate_ratio(short_path, long_path)

        # 读取图像
        raw_short, raw_pattern_short, im_short, bl_short, wl_short = read_img(short_path)
        raw_long, raw_pattern_long, im_long, bl_long, wl_long = read_img(long_path)

        # Short图像：归一化后应用ratio
        im_short_norm = (im_short - bl_short) / (wl_short - bl_short)
        im_short_ratio = im_short_norm * ratio
        im_short_ratio = np.clip(im_short_ratio, 0, 1)

        # Long图像：归一化（已经是ground truth）
        im_long_norm = (im_long - bl_long) / (wl_long - bl_long)
        im_long_norm = np.clip(im_long_norm, 0, 1)

        # 转换为RGB
        rgb_short = postprocess(raw_short, raw_pattern_short, im_short_ratio,
                               bl_short, wl_short, 16)
        rgb_long = postprocess(raw_long, raw_pattern_long, im_long_norm,
                              bl_long, wl_long, 16)

        # 创建可视化
        vis_path = create_pair_visualization(rgb_short, rgb_long,
                                            short_path, long_path,
                                            ratio, save_dir, filename)

        # 保存单独的short和long图像
        short_save_path = os.path.join(save_dir, f'{filename}_short.png')
        long_save_path = os.path.join(save_dir, f'{filename}_long.png')

        cv2.imwrite(short_save_path, rgb_short)
        cv2.imwrite(long_save_path, rgb_long)

        print(f"  Saved: {vis_path}")
        print(f"  Saved: {short_save_path}")
        print(f"  Saved: {long_save_path}")

        # 添加到HTML
        html_content += f"""
    <div class="pair">
        <h2>Pair {idx+1}: {os.path.basename(short_path)} & {os.path.basename(long_path)}</h2>
        <img src="{filename}_pair_comparison.png" alt="Pair {idx+1}">
        <div class="info">
            <p>Ratio: {ratio:.2f}x | Short: {metainfo(short_path)[0]} ISO, {metainfo(short_path)[1]}s | Long: {metainfo(long_path)[0]} ISO, {metainfo(long_path)[1]}s</p>
        </div>
    </div>
"""

        raw_short.close()
        raw_long.close()

    # 完成HTML
    html_content += """
</body>
</html>
"""

    html_path = os.path.join(save_dir, 'visualization.html')
    with open(html_path, 'w') as f:
        f.write(html_content.replace('{num_pairs}', str(len(pairs))))

    print(f"\n{'='*60}")
    print(f"Visualization complete!")
    print(f"Results saved to: {save_dir}")
    print(f"HTML viewer: {html_path}")
    print(f"{'='*60}")

    return save_dir


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='可视化LED few-shot微调数据集')
    parser.add_argument(
        '--txt_file',
        type=str,
        default='datasets/txtfiles/SID/SonyA7S2/fewshot_2x.txt',
        help='数据集txt文件路径'
    )
    parser.add_argument(
        '--data_root',
        type=str,
        default='/home/shared_files/datasets/led/Sony/Sony/',
        help='数据集根目录'
    )
    parser.add_argument(
        '--save_dir',
        type=str,
        default='inference/fewshot_visualization',
        help='可视化结果保存目录'
    )

    args = parser.parse_args()

    visualize_fewshot_dataset(args.txt_file, args.data_root, args.save_dir)