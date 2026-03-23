"""
This file is a modified version of image_process.py with the following key changes:

1. FIXED: read_img() function - Corrected white level detection logic.
   Original code used numpy array comparison with None (if (white_level == None).any()),
   which fails when raw.camera_white_level_per_channel returns None directly.
   Now uses proper Python 'is not None' check first.

2. ADDED: RepNR architecture support in image_process().
   When using LED-finetuned models with RepNR blocks, the script now properly
   builds the architecture with auxiliary convolution layers for deployment.
   This enables processing with models finetuned using the LED pipeline.

3. ADDED: Debug print statement in processing loop.
   Outputs the file path being saved, useful for tracking batch processing progress.

4. ADDED: Visualization comparison between original and denoised images.
   Saves both the original RAW (after applying ratio but before denoising) and
   the model-processed output, with side-by-side comparison visualization.

These changes allow the script to work correctly with:
- RAW files that don't have camera_white_level_per_channel metadata
- LED/UltraLED finetuned models with RepNR blocks
- Visual comparison of denoising results
"""

from led.archs import build_network
from led.utils.options import yaml_load
from led.data.raw_utils import metainfo, pack_raw_bayer, depack_raw_bayer
import rawpy
import torch
from copy import deepcopy
import argparse
import glob
import numpy as np
import cv2
import os
from tqdm import tqdm
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def load_network(net, load_path, strict=True, param_key='params'):
    """Load network.

    Args:
        load_path (str): The path of networks to be loaded.
        net (nn.Module): Network.
        strict (bool): Whether strictly loaded.
        param_key (str): The parameter key of loaded network. If set to
            None, use the root 'path'.
            Default: 'params'.
    """
    load_net = torch.load(load_path, map_location=lambda storage, loc: storage)
    if param_key is not None:
        if param_key not in load_net and 'params' in load_net:
            param_key = 'params'
            print('Loading: params_ema does not exist, use params.')
        load_net = load_net[param_key]
    print(f'Loading {net.__class__.__name__} model from {load_path}, with param key: [{param_key}].')
    # remove unnecessary 'module.'
    for k, v in deepcopy(load_net).items():
        if k.startswith('module.'):
            load_net[k[7:]] = v
            load_net.pop(k)
    net.load_state_dict(load_net, strict=strict)


def print_model_info(net, model_name='Model'):
    """打印模型的参数量和大小信息。

    Args:
        net: PyTorch模型
        model_name: 模型名称，用于打印输出
    """
    from led.archs.repnr_utils import RepNRBase

    print(f'\n{"="*60}')
    print(f'{model_name} 参数统计:')
    print(f'{"="*60}')

    # 检查是否为 RepNRBase 模型
    if isinstance(net, RepNRBase):
        # RepNRBase 包含 base_module 和 repnr_module
        base_params = sum(p.numel() for p in net.base_module.parameters())
        repnr_params = sum(p.numel() for p in net.repnr_module.parameters())

        # 实际保存的参数量（只有 repnr_module）
        saved_params = repnr_params
        saved_size_mb = saved_params * 4 / (1024 * 1024)

        # 内存中的总参数量
        total_params = base_params + repnr_params

        print(f'  模型类型: RepNRBase (包含 base_module + repnr_module)')
        print(f'  ─────────────────────────────────────────')
        print(f'  base_module 参数量:   {base_params:,d} (冻结，用于deploy)')
        print(f'  repnr_module 参数量:  {repnr_params:,d} (实际保存的权重)')
        print(f'  ─────────────────────────────────────────')
        print(f'  内存中总参数量:       {total_params:,d}')
        print(f'  实际保存的参数量:     {saved_params:,d}')
        print(f'  权重文件大小:         {saved_size_mb:.2f} MB (float32)')
        print(f'{"="*60}')
        print(f'  注: RepNRBase 在内存中保存了两份模型参数，')
        print(f'      但权重文件只保存 repnr_module 的参数。')
        print(f'{"="*60}\n')
    else:
        # 普通模型
        total_params = sum(p.numel() for p in net.parameters())
        trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        # 计算模型大小 (假设float32，每个参数4字节)
        model_size_bytes = total_params * 4
        model_size_kb = model_size_bytes / 1024
        model_size_mb = model_size_kb / 1024

        # 根据大小选择合适的单位
        if model_size_mb >= 1:
            size_str = f'{model_size_mb:.2f} MB'
        else:
            size_str = f'{model_size_kb:.2f} KB'

        print(f'  总参数量:       {total_params:,d}')
        print(f'  可训练参数:     {trainable_params:,d}')
        print(f'  冻结参数:       {frozen_params:,d}')
        print(f'  模型大小:       {size_str} (float32)')
        print(f'{"="*60}\n')


def get_available_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def read_img(raw_path):
    """Read RAW image and extract metadata.

    CHANGE from image_process.py:
    - Fixed white level detection logic (lines 53-59).
      Original code used: if (white_level == None).any() which fails when
      raw.camera_white_level_per_channel returns None (not array).
      Now checks: if raw.camera_white_level_per_channel is not None
      This prevents TypeError when processing certain RAW files.
    """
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


def postprocess(raw, raw_pattern, im, bl, wl, output_bps=16):
    im = im * (wl - bl) + bl
    im = im.numpy()[0]
    im = depack_raw_bayer(im, raw_pattern)
    H, W = im.shape
    raw.raw_image_visible[:H, :W] = im
    # 使用原始相机白平衡，但禁用自动亮度调整
    rgb = raw.postprocess(use_camera_wb=True, half_size=False, no_auto_bright=True, output_bps=output_bps)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return rgb


def create_comparison_visualization(original_rgb, denoised_rgb, filename, ratio, save_dir, fintune=False):
    """Create side-by-side comparison visualization of original and denoised images.

    Args:
        original_rgb: Original image (after ratio applied but before denoising) in BGR format
        denoised_rgb: Denoised image in BGR format
        filename: Name of the file being processed
        ratio: Digital gain ratio applied
        save_dir: Directory to save the visualization
    """
    # Ensure images are in uint8 format for display
    if original_rgb.dtype == np.uint16:
        original_display = (original_rgb / 257).astype(np.uint8)
    else:
        original_display = original_rgb

    if denoised_rgb.dtype == np.uint16:
        denoised_display = (denoised_rgb / 257).astype(np.uint8)
    else:
        denoised_display = denoised_rgb

    # Create figure with subplots
    fig = plt.figure(figsize=(18, 8))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.05])

    # Original image (after ratio, before denoising)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(original_display, cv2.COLOR_BGR2RGB))
    ax1.set_title(f'Original (Ratio={ratio:.1f}x)', fontsize=14, fontweight='bold')
    ax1.axis('off')

    # Denoised image
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(denoised_display, cv2.COLOR_BGR2RGB))
    ax2.set_title('Denoised Output', fontsize=14, fontweight='bold')
    ax2.axis('off')

    # Difference visualization (optional)
    ax3 = fig.add_subplot(gs[0, 2])
    diff = cv2.absdiff(original_display, denoised_display)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    im = ax3.imshow(diff_gray, cmap='hot', aspect='auto')
    ax3.set_title('Difference\n(Noise Removed)', fontsize=12, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.suptitle(f'File: {filename}', fontsize=16, fontweight='bold', y=1.02)

    # Save visualization
    if fintune:
        vis_path = os.path.join(save_dir, f'{filename}_comparison_fintune.png')
    else:
        vis_path = os.path.join(save_dir, f'{filename}_comparison.png')
    plt.savefig(vis_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    return vis_path

@torch.no_grad()
def image_process():
    parser = argparse.ArgumentParser(
        description='LED/UltraLED RAW图像降噪处理脚本。使用预训练模型对低光照RAW图像进行降噪处理并输出RGB图像。'
    )
    parser.add_argument(
        '-p', '--pretrained_network', type=str, required=True,
        help='预训练模型权重文件的路径 (.pth文件)。这是降噪网络的学习参数文件。'
    )
    parser.add_argument(
        '--data_path', type=str, required=True,
        help='输入RAW图像文件夹路径。该文件夹中应只包含RAW格式图像(如.ARW, .CR2等)。'
    )
    parser.add_argument(
        '--save_path', type=str, default='inference/image_process',
        help='输出RGB图像的保存文件夹路径。默认: "inference/image_process"'
    )
    parser.add_argument(
        '-opt', '--network_options', default='options/base/network_g/unet.yaml',
        help='网络架构配置文件(YAML格式)。定义了UNet/Restormer/NAFNet等网络结构。默认: "options/base/network_g/unet.yaml"'
    )
    parser.add_argument(
        '--ratio', '--dgain', type=float, default=1.0,
        help='数字增益倍数(Digital Gain)，用于提亮图像。值越大图像越亮但噪声也越多。默认: 1.0(不提亮)'
    )
    parser.add_argument(
        '--target_exposure', type=float,
        help='目标曝光值。设置后将自动计算所需的ratio值，覆盖--ratio参数。用于精确控制输出亮度。'
    )
    parser.add_argument(
        '--bps', '--output_bps', type=int, default=16,
        help='输出PNG图像的位深度，可选8或16。16位保留更多细节但文件更大。默认: 16'
    )
    parser.add_argument(
        '--led', action='store_true',
        help='使用LED微调的模型时启用此标志。启用后会加载params_deploy参数而不是params。'
    )
    parser.add_argument(
        '--save_comparison', action='store_true',
        help='保存原始图像与降噪后图像的对比可视化。会生成并排对比图，便于观察降噪效果。'
    )
    parser.add_argument(
        '--save_original', action='store_true',
        help='同时保存原始RAW图像经过ratio提亮但未降噪的RGB图像，便于与降噪结果对比。'
    )
    parser.add_argument(
        '--finetune', action='store_true',
        help='使用LED微调的模型时启用此标志。启用后会加载params_deploy参数而不是params。'
    )
    args = parser.parse_args()

    print('Building network...')
    opt_dict = yaml_load(args.network_options)
    network_g = build_network(opt_dict['network_g'])

    # 首先检查检查点的内容以确定模型类型
    load_net_temp = torch.load(args.pretrained_network, map_location=lambda storage, loc: storage)
    has_params_deploy = 'params_deploy' in load_net_temp
    del load_net_temp

    # CHANGE from image_process.py: Added RepNR (Reparameterizable Noise-aware) architecture support.
    # RepNR blocks allow camera-specific finetuning. If using a finetuned checkpoint
    # (not deployed/merged), auxiliary convolution layers with zero initialization
    # are added. This enables deploying the model to original architecture.
    # See led/archs/repnr_utils.py for details.
    #
    # 逻辑：
    # 1. 如果检查点有 params_deploy -> 部署模型，使用标准架构，加载 params_deploy
    # 2. 如果检查点只有 params -> 预训练或微调中的模型，需要构建 RepNR 架构，加载 params
    #    - 如果是微调模型（实验目录中的net_g_latest.pth），添加 aux_conv_opts
    if 'repnr_opt' in opt_dict and not has_params_deploy:
        repnr_opt = opt_dict['repnr_opt']
        # 只有在微调检查点（ experiments/.../net_g_latest.pth）时才添加辅助卷积层
        # 预训练模型的路径通常包含 model_weights，微调模型的路径通常包含 experiments
        # is_finetune_checkpoint = 'experiments' in args.pretrained_network and 'net_g_latest' in args.pretrained_network
        if args.finetune:
            print('  Building RepNR architecture with auxiliary conv layers from finetune checkpoint...')
            repnr_opt['aux_conv_opts'] = {
                'bias': True,
                'init': 'zero_init_'
            }
        else:
            print('  Building RepNR architecture from pretrain checkpoint (no aux layers)...')
        from led.archs.repnr_utils import build_repnr_arch_from_base
        network_g = build_repnr_arch_from_base(network_g, **repnr_opt)
        param_key = 'params'
    elif has_params_deploy:
        param_key = 'params_deploy'
    else:
        param_key = 'params'

    print(f'Loading checkpoint with param_key: {param_key}...')
    load_network(network_g, args.pretrained_network, param_key=param_key)

    # 打印模型参数量和大小信息
    print_model_info(network_g, model_name='Denoising Network')

    device = get_available_device()
    network_g = network_g.to(device)
    raw_paths = list(sorted(glob.glob(f'{args.data_path}/*')))
    ratio = args.ratio
    os.makedirs(args.save_path, exist_ok=True)

    for raw_path in tqdm(raw_paths):
        if args.target_exposure is not None:
            iso, exp_time = metainfo(raw_path)
            ratio = args.target_exposure / (iso * exp_time)
        raw, raw_pattern, im, bl, wl = read_img(raw_path)
        im = (im - bl) / (wl - bl)
        im_ratio = (im * ratio).clip(max=torch.tensor(1.0))
        im_input = im_ratio.to(device)

        # Process through network
        result = network_g(im_input)
        result = result.clip(0, 1).cpu()

        # Postprocess denoised output
        rgb_denoised = postprocess(raw, raw_pattern, result, bl, wl, args.bps)

        # CHANGE from image_process.py: Added visualization comparison and original image saving.
        # Save original image (after ratio but before denoising) if requested
        if args.save_original or args.save_comparison:
            rgb_original = postprocess(raw, raw_pattern, im_ratio, bl, wl, args.bps)

        if args.save_original:
            original_save_path = raw_path.replace(args.data_path, args.save_path).replace(
                os.path.splitext(raw_path)[1], '_original.png')
            if args.finetune:
                original_save_path = original_save_path.replace('.png', '_fintune.png')
            print(f'Original: {original_save_path}')
            cv2.imwrite(original_save_path, rgb_original)

        # Save comparison visualization if requested
        if args.save_comparison:
            filename = os.path.splitext(os.path.basename(raw_path))[0]
            vis_path = create_comparison_visualization(
                rgb_original, rgb_denoised, filename, ratio, args.save_path, args.finetune)
            print(f'Comparison: {vis_path}')

        # Save denoised output
        denoised_save_path = raw_path.replace(args.data_path, args.save_path)+'.png'
        if args.finetune:
            denoised_save_path = denoised_save_path.replace('.png', '_fintune.png')
        print(f'Denoised: {denoised_save_path}')
        cv2.imwrite(denoised_save_path, rgb_denoised)
        raw.close()

if __name__ == '__main__':
    image_process()
