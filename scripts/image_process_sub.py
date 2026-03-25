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


def print_model_info(net, model_name='Model', input_shape=(1, 4, 256, 256)):
    """打印模型的参数量、大小和FLOPs信息。

    Args:
        net: PyTorch模型
        model_name: 模型名称，用于打印输出
        input_shape: 输入张量形状，用于计算FLOPs (B, C, H, W)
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

        # 计算 FLOPs
        flops_info = calculate_flops(net, input_shape, model_type='RepNRBase')
        if flops_info:
            print(f'  ─────────────────────────────────────────')
            print(f'  FLOPs:                {flops_info["flops_str"]}')
            print(f'  MACs:                 {flops_info["macs_str"]}')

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

        # 计算 FLOPs
        flops_info = calculate_flops(net, input_shape, model_type='Normal')
        if flops_info:
            print(f'  ─────────────────────────────────────────')
            print(f'  FLOPs:          {flops_info["flops_str"]}')
            print(f'  MACs:           {flops_info["macs_str"]}')

        print(f'{"="*60}\n')


def calculate_flops(model, input_shape=(1, 4, 256, 256), model_type='Normal'):
    """计算模型的FLOPs和MACs。

    Args:
        model: PyTorch模型
        input_shape: 输入张量形状 (B, C, H, W)
        model_type: 模型类型 ('Normal' 或 'RepNRBase')

    Returns:
        dict: 包含FLOPs和MACs信息的字典，计算失败返回None
    """
    try:
        # 尝试导入 fvcore 库 (更准确的 FLOPs 计算)
        from fvcore.nn import FlopCountAnalysis
        use_fvcore = True
    except ImportError:
        use_fvcore = False
        print(f'  [提示] 未安装 fvcore 库')
        try:
            # 尝试导入 thop 库作为备选
            from thop import profile, clever_format
        except ImportError:
            print(f'  [提示] 未安装 fvcore 或 thop 库，无法计算 FLOPs')
            print(f'         安装命令: pip install fvcore 或 pip install thop')
            return None

    try:
        # 创建输入张量
        input_tensor = torch.randn(input_shape)

        # 对于 RepNRBase 模型，需要特殊处理
        from led.archs.repnr_utils import RepNRBase
        if model_type == 'RepNRBase' and isinstance(model, RepNRBase):
            model_to_profile = model.repnr_module
            # 对于 fvcore，使用 deploy 后的模型进行计算
            # 因为 RepNRConv2d 的 F.conv2d 调用无法被正确追踪
            if use_fvcore:
                # 使用 deploy 方法获取融合后的标准 Conv2d 模型
                model_to_profile = model.deploy()
        else:
            model_to_profile = model

        # 计算FLOPs
        model_to_profile.eval()
        with torch.no_grad():
            if use_fvcore:
                # 使用 fvcore 计算
                flop_counter = FlopCountAnalysis(model_to_profile, input_tensor)
                flops = flop_counter.total()
                params = sum(p.numel() for p in model_to_profile.parameters())
            else:
                # 使用 thop 计算
                flops, params = profile(model_to_profile, inputs=(input_tensor,), verbose=False)

        # 格式化输出
        if use_fvcore:
            # fvcore 风格的格式化
            flops_formatted = _format_number(flops)
            macs_formatted = _format_number(flops // 2)
        else:
            from thop import clever_format
            flops_formatted, _ = clever_format([flops, 1], "%.2f")
            macs_formatted, _ = clever_format([flops // 2, 1], "%.2f")

        macs = flops // 2  # MACs ≈ FLOPs / 2

        return {
            'flops': flops,
            'macs': macs,
            'flops_str': flops_formatted,
            'macs_str': macs_formatted,
            'params': params
        }
    except Exception as e:
        print(f'  [警告] FLOPs 计算失败: {str(e)}')
        import traceback
        traceback.print_exc()
        return None


def _format_number(num):
    """格式化大数字为可读字符串。"""
    if num >= 1e9:
        return f"{num / 1e9:.2f}G"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return f"{num:.2f}"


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


def safe_imwrite(path, img, debug_name='image'):
    """安全地保存图像，检测并处理 NaN/Inf 值。

    Args:
        path: 保存路径
        img: 图像数据 (numpy array)
        debug_name: 用于调试输出的名称

    Returns:
        bool: 是否成功保存
    """
    # 检查图像是否有效
    if img is None:
        print(f'  [Warning] {debug_name} is None')
        return False

    # 检查 NaN 和 Inf
    if np.isnan(img).any():
        nan_count = np.isnan(img).sum()
        print(f'  [Warning] {debug_name} contains {nan_count} NaN values, replacing with 0')
        img = np.nan_to_num(img, nan=0.0)

    if np.isinf(img).any():
        inf_count = np.isinf(img).sum()
        print(f'  [Warning] {debug_name} contains {inf_count} Inf values, clipping...')
        img = np.nan_to_num(img, posinf=65535, neginf=0)

    # 确保数据类型正确
    if img.dtype == np.float32 or img.dtype == np.float64:
        # 对于 float 类型，裁剪到有效范围
        if img.max() > 65535 or img.min() < 0:
            print(f'  [Warning] {debug_name} range: [{img.min():.1f}, {img.max():.1f}], clipping to valid range')
        img = np.clip(img, 0, 65535).astype(np.uint16)

    # 检查图像形状
    if len(img.shape) not in [2, 3]:
        print(f'  [Warning] {debug_name} has invalid shape: {img.shape}')
        return False

    # 保存图像
    success = cv2.imwrite(path, img)
    if not success:
        print(f'  [Error] Failed to save {debug_name} to {path}')
    return success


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
    parser.add_argument(
        '--input_size', type=int, nargs=2, default=[128, 128],
        metavar=('HEIGHT', 'WIDTH'),
        help='用于计算FLOPs的输入图像尺寸 (高 宽)。默认: 128 128'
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
    input_shape = (1, 4, args.input_size[0], args.input_size[1])
    print_model_info(network_g, model_name='Denoising Network', input_shape=input_shape)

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

        # 检查模型输出是否包含 NaN/Inf
        if torch.isnan(result).any():
            nan_count = torch.isnan(result).sum().item()
            print(f'  [Warning] Model output contains {nan_count} NaN values!')
            result = torch.nan_to_num(result, nan=0.0)
        if torch.isinf(result).any():
            inf_count = torch.isinf(result).sum().item()
            print(f'  [Warning] Model output contains {inf_count} Inf values!')
            result = torch.nan_to_num(result, posinf=1.0, neginf=0.0)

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
            safe_imwrite(original_save_path, rgb_original, debug_name='original')

        # Save comparison visualization if requested
        if args.save_comparison:
            filename = os.path.splitext(os.path.basename(raw_path))[0]
            if args.finetune:
                filename += '_fintune'
            vis_path = create_comparison_visualization(
                rgb_original, rgb_denoised, filename, ratio, args.save_path, args.finetune)
            print(f'Comparison: {vis_path}')

        # Save denoised output
        denoised_save_path = raw_path.replace(args.data_path, args.save_path)+'.png'
        if args.finetune:
            denoised_save_path = denoised_save_path.replace('.png', '_fintune.png')
        print(f'Denoised: {denoised_save_path}')
        safe_imwrite(denoised_save_path, rgb_denoised, debug_name='denoised')
        raw.close()

if __name__ == '__main__':
    image_process()
