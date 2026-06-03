"""
测试预训练模型在RAW10数据上的去噪性能
数据格式：MIPI RAW10 packed (1280x720, RGGB bayer)
"""
import numpy as np
import torch
import cv2
import os
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from led.archs import build_network
from led.utils.options import yaml_load
from led.data.raw_utils import pack_raw_bayer, depack_raw_bayer


def unpack_raw10_mipi(bin_path, W=1280, H=720):
    """
    解包MIPI RAW10格式数据

    Args:
        bin_path: bin文件路径
        W, H: 图像宽高

    Returns:
        raw: uint16数组，10-bit数据 (0-1023)
    """
    buf = np.fromfile(bin_path, dtype=np.uint8)
    expected = W * H * 5 // 4  # RAW10 packed
    if buf.size != expected:
        raise ValueError(f"文件大小不匹配: {buf.size} bytes, 预期 {expected} bytes")

    # MIPI RAW10 unpack: 每5字节 -> 4像素 (10-bit)
    p = buf.reshape(-1, 5).astype(np.uint16)
    b0, b1, b2, b3, b4 = p[:, 0], p[:, 1], p[:, 2], p[:, 3], p[:, 4]

    px0 = (b0 << 2) | (b4 & 0x03)
    px1 = (b1 << 2) | ((b4 >> 2) & 0x03)
    px2 = (b2 << 2) | ((b4 >> 4) & 0x03)
    px3 = (b3 << 2) | ((b4 >> 6) & 0x03)

    raw = np.empty(W * H, dtype=np.uint16)
    raw[0::4] = px0
    raw[1::4] = px1
    raw[2::4] = px2
    raw[3::4] = px3
    raw = raw.reshape(H, W)

    return raw


def load_network(net, load_path, strict=True, param_key='params'):
    """加载网络权重"""
    load_net = torch.load(load_path, map_location=lambda storage, loc: storage)
    if param_key is not None:
        if param_key not in load_net and 'params' in load_net:
            param_key = 'params'
            print(f'Loading: {param_key} not found, using params')
        load_net = load_net[param_key]
    print(f'从 {load_path} 加载模型，参数键: [{param_key}]')

    # remove 'module.'
    from copy import deepcopy
    for k, v in deepcopy(load_net).items():
        if k.startswith('module.'):
            load_net[k[7:]] = v
            load_net.pop(k)
    net.load_state_dict(load_net, strict=strict)


def get_available_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def create_comparison_visualization(noisy_rgb, denoised_rgb, clean_rgb,
                                      filename, ratio, save_path,
                                      metrics=None):
    """
    创建三张图的对比可视化（noisy、denoised、clean）

    Args:
        noisy_rgb: 噪声图（BGR格式）
        denoised_rgb: 去噪结果（BGR格式）
        clean_rgb: 真实干净图（BGR格式）
        filename: 文件名
        ratio: 增益倍数
        save_path: 保存路径
        metrics: 可选的指标字典 {'psnr': x, 'ssim': y}
    """
    # 转换为uint8格式显示
    def to_uint8(img):
        if img.dtype == np.uint16:
            return (img / 257).astype(np.uint8)
        elif img.dtype == np.float32 or img.dtype == np.float64:
            return np.clip(img, 0, 255).astype(np.uint8)
        return img

    noisy_display = to_uint8(noisy_rgb)
    denoised_display = to_uint8(denoised_rgb)
    clean_display = to_uint8(clean_rgb)

    # 创建图表
    fig = plt.figure(figsize=(20, 8))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 0.3])

    # Row 1: 三张主图
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(noisy_display, cv2.COLOR_BGR2RGB))
    title1 = f'Noisy Input (Ratio={ratio:.1f}x)'
    ax1.set_title(title1, fontsize=14, fontweight='bold')
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(denoised_display, cv2.COLOR_BGR2RGB))
    title2 = 'Denoised Output'
    if metrics and 'psnr_denoised' in metrics:
        title2 += f'\nPSNR: {metrics["psnr_denoised"]:.2f}dB'
    ax2.set_title(title2, fontsize=14, fontweight='bold')
    ax2.axis('off')

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(cv2.cvtColor(clean_display, cv2.COLOR_BGR2RGB))
    title3 = 'Ground Truth (Clean)'
    if metrics and 'psnr_noisy' in metrics:
        title3 += f'\nPSNR: {metrics["psnr_noisy"]:.2f}dB'
    ax3.set_title(title3, fontsize=14, fontweight='bold')
    ax3.axis('off')

    # Difference图
    ax4 = fig.add_subplot(gs[0, 3])
    diff_denoised_clean = cv2.absdiff(denoised_display, clean_display)
    diff_gray = cv2.cvtColor(diff_denoised_clean, cv2.COLOR_BGR2GRAY)
    im = ax4.imshow(diff_gray, cmap='hot', aspect='auto')
    ax4.set_title('Difference\n(Denoised vs Clean)', fontsize=12, fontweight='bold')
    ax4.axis('off')
    plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

    # Row 2: 统计信息
    ax_info = fig.add_subplot(gs[1, :])
    ax_info.axis('off')

    info_text = f'File: {filename}\n'
    info_text += f'Ratio: {ratio:.1f}x | '
    if metrics:
        info_text += f'Noisy PSNR: {metrics.get("psnr_noisy", 0):.2f}dB | '
        info_text += f'Denoised PSNR: {metrics.get("psnr_denoised", 0):.2f}dB | '
        if 'psnr_improvement' in metrics:
            info_text += f'Improvement: +{metrics["psnr_improvement"]:.2f}dB'

    ax_info.text(0.5, 0.5, info_text, ha='center', va='center',
                 fontsize=12, family='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

    plt.tight_layout()
    vis_file = os.path.join(save_path, f'{filename}_comparison_ratio{ratio:.0f}.png')
    plt.savefig(vis_file, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f'可视化保存: {vis_file}')
    return vis_file


def calculate_psnr(img1, img2):
    """计算PSNR（峰值信噪比）"""
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr


def simple_demosaic(raw, pattern='RGGB'):
    """
    简单的双线性demosaic算法

    Args:
        raw: RAW图像 (H, W), uint16
        pattern: bayer pattern ('RGGB', 'GRBG', etc.)

    Returns:
        rgb: RGB图像 (H, W, 3), uint8
    """
    H, W = raw.shape

    # 转换到8-bit
    raw8 = ((raw.astype(np.uint32) * 255 + 511) // 1023).astype(np.float32)

    # RGGB masks
    yy, xx = np.indices((H, W))
    if pattern == 'RGGB':
        r_mask = ((yy % 2 == 0) & (xx % 2 == 0)).astype(np.float32)
        g_mask = (((yy % 2 == 0) & (xx % 2 == 1)) | ((yy % 2 == 1) & (xx % 2 == 0))).astype(np.float32)
        b_mask = ((yy % 2 == 1) & (xx % 2 == 1)).astype(np.float32)
    else:
        raise NotImplementedError(f"Pattern {pattern} not implemented")

    # 双线性插值
    def interp(channel_mask):
        v = raw8 * channel_mask
        w = channel_mask
        s = v.copy()
        c = w.copy()
        for dy, dx in [(0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]:
            s += np.roll(np.roll(v, dy, axis=0), dx, axis=1)
            c += np.roll(np.roll(w, dy, axis=0), dx, axis=1)
        return s / np.maximum(c, 1e-6)

    R = interp(r_mask)
    G = interp(g_mask)
    B = interp(b_mask)

    rgb = np.stack([R, G, B], axis=-1)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    return rgb


def process_raw_with_model(raw, model, device, ratio=1.0, black_level=64, white_level=1023):
    """
    使用模型处理RAW图像

    Args:
        raw: RAW图像 (H, W), uint16, 10-bit数据
        model: 噪声模型
        device: 计算设备
        ratio: 数字增益倍数
        black_level: 黑电平（默认64，10-bit常见值）
        white_level: 白电平（默认1023 for 10-bit）

    Returns:
        denoised_raw: 去噪后的RAW图像 (H, W), uint16
    """
    H, W = raw.shape

    # Pack raw to 4-channel (RGGB)
    # RGGB pattern: [[0, 1], [3, 2]]  R=0, G1=1, B=2, G2=3
    # 注意：必须包含所有4个通道类型（0,1,2,3）
    raw_pattern = np.array([[0, 1], [3, 2]])
    raw_packed = pack_raw_bayer(raw, raw_pattern)  # 输出 (4, H//2, W//2)

    # 归一化到[0, 1]
    raw_normalized = (raw_packed.astype(np.float32) - black_level) / (white_level - black_level)

    # 应用数字增益
    raw_ratio = np.clip(raw_normalized * ratio, 0, 1)

    # 转换为tensor (1, 4, H//2, W//2)
    input_tensor = torch.from_numpy(raw_ratio[np.newaxis]).contiguous().to(device)

    # 模型推理
    with torch.no_grad():
        output = model(input_tensor)

    # Clip输出
    output = torch.clamp(output, 0, 1).cpu()

    # 反归一化
    denoised_packed = (output.numpy()[0] * (white_level - black_level) + black_level).astype(np.uint16)

    # Depack to RAW
    denoised_raw = depack_raw_bayer(denoised_packed, raw_pattern)

    return denoised_raw


@torch.no_grad()
def test_model():
    parser = argparse.ArgumentParser(description='测试预训练模型在RAW10数据上的去噪性能')
    parser.add_argument('-p', '--pretrained_network', type=str, required=True,
                        help='预训练模型权重路径 (.pth文件)')
    parser.add_argument('--data_path', type=str,
                        default='/home/shared_files/datasets/led/fintune-dataset/',
                        help='数据集路径，包含bin文件')
    parser.add_argument('--save_path', type=str,
                        default='inference/raw10_test',
                        help='结果保存路径')
    parser.add_argument('-opt', '--network_options', type=str,
                        default='options/base/network_g/no_skip_denoise_net_v2.yaml',
                        help='网络架构配置文件')
    parser.add_argument('--ratios', type=float, nargs='+',
                        default=[1, 8, 16, 32],
                        help='测试的ratio值列表')
    parser.add_argument('--pairs', type=int, nargs='+',
                        default=[1, 2],
                        help='测试的配对编号列表')
    parser.add_argument('--black_level', type=int, default=64,
                        help='黑电平值（10-bit默认64）')
    parser.add_argument('--white_level', type=int, default=1023,
                        help='白电平值（10-bit默认1023）')

    args = parser.parse_args()

    print('='*60)
    print('RAW10 噪声模型测试')
    print('='*60)

    # 构建网络
    print('构建网络...')
    opt_dict = yaml_load(args.network_options)

    # 检查checkpoint是否有params_deploy键
    checkpoint = torch.load(args.pretrained_network, map_location='cpu')
    has_params_deploy = 'params_deploy' in checkpoint
    del checkpoint

    # 构建基础网络
    network_g = build_network(opt_dict['network_g'])

    # 如果配置中有repnr_opt，且checkpoint没有params_deploy，需要构建RepNR架构
    if 'repnr_opt' in opt_dict and not has_params_deploy:
        print('  添加RepNR架构支持（预训练模型）...')
        from led.archs.repnr_utils import build_repnr_arch_from_base
        repnr_opt = opt_dict['repnr_opt']
        network_g = build_repnr_arch_from_base(network_g, **repnr_opt)
        param_key = 'params'
    elif has_params_deploy:
        param_key = 'params_deploy'
        print('  使用部署模型（已融合RepNR）...')
    else:
        param_key = 'params'

    # 加载权重
    print(f'加载模型权重: {args.pretrained_network}')
    load_network(network_g, args.pretrained_network, param_key=param_key)

    # 设备
    device = get_available_device()
    print(f'使用设备: {device}')
    network_g = network_g.to(device)

    # 创建保存目录
    os.makedirs(args.save_path, exist_ok=True)

    # 测试不同ratio值
    for ratio in args.ratios:
        print(f'\n测试 ratio={ratio}x')

        for pair_id in args.pairs:
            print(f'  处理配对 {pair_id}...')

            # 加载bin文件
            noisy_bin = os.path.join(args.data_path, f'noisy_{pair_id}.bin')
            clean_bin = os.path.join(args.data_path, f'clean_{pair_id}.bin')

            if not os.path.exists(noisy_bin) or not os.path.exists(clean_bin):
                print(f'  [Warning] 配对 {pair_id} 文件不存在')
                continue

            # 解包RAW10数据
            noisy_raw = unpack_raw10_mipi(noisy_bin)
            clean_raw = unpack_raw10_mipi(clean_bin)

            # 模型去噪
            denoised_raw = process_raw_with_model(
                noisy_raw, network_g, device,
                ratio=ratio,
                black_level=args.black_level,
                white_level=args.white_level
            )

            # Demosaic到RGB（用于可视化）
            noisy_rgb = simple_demosaic(noisy_raw * ratio, pattern='RGGB')
            denoised_rgb = simple_demosaic(denoised_raw, pattern='RGGB')
            clean_rgb = simple_demosaic(clean_raw, pattern='RGGB')

            # 计算PSNR
            psnr_noisy = calculate_psnr(noisy_rgb, clean_rgb)
            psnr_denoised = calculate_psnr(denoised_rgb, clean_rgb)
            psnr_improvement = psnr_denoised - psnr_noisy

            metrics = {
                'psnr_noisy': psnr_noisy,
                'psnr_denoised': psnr_denoised,
                'psnr_improvement': psnr_improvement
            }

            print(f'    Noisy PSNR: {psnr_noisy:.2f}dB')
            print(f'    Denoised PSNR: {psnr_denoised:.2f}dB')
            print(f'    Improvement: +{psnr_improvement:.2f}dB')

            # 保存可视化
            filename = f'pair{pair_id}_ratio{ratio}'
            create_comparison_visualization(
                noisy_rgb, denoised_rgb, clean_rgb,
                filename, ratio, args.save_path,
                metrics=metrics
            )

            # 保存单独的图像
            cv2.imwrite(os.path.join(args.save_path, f'{filename}_noisy.png'), noisy_rgb)
            cv2.imwrite(os.path.join(args.save_path, f'{filename}_denoised.png'), denoised_rgb)
            cv2.imwrite(os.path.join(args.save_path, f'{filename}_clean.png'), clean_rgb)

    print('\n测试完成！')
    print(f'结果保存在: {args.save_path}')


if __name__ == '__main__':
    test_model()