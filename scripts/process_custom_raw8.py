#!/usr/bin/env python3
"""
处理自定义 RAW8 bin 格式图像的降噪脚本

功能:
1. 读取自定义 bin 格式的 RAW8 图像数据 (BGGR Bayer模式)
2. 进行预处理 (黑/白电平归一化, ratio提亮)
3. 加载 LED 预训练模型进行降噪推理
4. 后处理输出为可视化 RGB 图像并保存

使用方法:
    python scripts/process_custom_raw8.py

作者: Claude Code
"""

import sys
import os
import numpy as np
import cv2
import torch
from copy import deepcopy

# LED 项目模块
from led.archs import build_network
from led.archs.repnr_utils import build_repnr_arch_from_base, RepNRBase
from led.utils.options import yaml_load
from led.data.raw_utils import pack_raw_bayer, depack_raw_bayer

# matplotlib 用于可视化
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ============== 配置参数 ==============
BIN_FILE_PATH = '/home/shared_files/datasets/led/temp/raw8_night_1280_720.bin'
MODEL_PATH = '/home/lizhengwu/desktop/LED/experiments/norepnr_Tiny_LED_Pretrain_16_200k_100-300_crop128_512/models/net_g_215096.pth'
NETWORK_CONFIG = '/home/lizhengwu/desktop/LED/options/base/network_g/repnr_unet_tiny_16.yaml'
OUTPUT_DIR = '/home/shared_files/datasets/led/temp/output'

# 图像参数
WIDTH = 1280
HEIGHT = 720
BLACK_LEVEL = 15      # 黑电平
WHITE_LEVEL = 255     # 白电平 (RAW8 最大值)
RATIO = 70            # 数字增益倍数

# Bayer 模式: BGGR
# raw_pattern 定义每个位置的通道类型:
#   0 = R, 1 = G1, 2 = B, 3 = G2
# BGGR 模式: B(0,0), G1(0,1), G2(1,0), R(1,1)
# 注意: 必须区分 G1 和 G2，否则 pack_raw_bayer 会失败
RAW_PATTERN_BGGR = np.array([[2, 1],  # B, G1
                              [3, 0]]) # G2, R


# ============== 核心函数 ==============

def load_raw8_bin(path, width, height):
    """读取 RAW8 bin 格式文件

    Args:
        path: bin 文件路径
        width: 图像宽度
        height: 图像高度

    Returns:
        np.ndarray: RAW8 数据 (height, width), dtype=uint8
    """
    filesize = os.path.getsize(path)
    expect = width * height

    print(f'[INFO] RAW 文件: {path}')
    print(f'[INFO] 文件大小: {filesize} bytes')
    print(f'[INFO] 期望大小: {expect} bytes (W={width}, H={height})')

    if filesize != expect:
        raise ValueError(f'文件大小不匹配: 实际={filesize}, 期望={expect}')

    raw = np.fromfile(path, dtype=np.uint8)
    raw = raw.reshape((height, width))

    print(f'[INFO] RAW 数据范围: [{raw.min()}, {raw.max()}]')
    print(f'[INFO] RAW 数据形状: {raw.shape}')

    return raw


def load_network(net, load_path, strict=True, param_key='params'):
    """加载网络权重

    Args:
        net: 网络模型
        load_path: 权重文件路径
        strict: 是否严格加载
        param_key: 权重键名
    """
    load_net = torch.load(load_path, map_location=lambda storage, loc: storage)

    if param_key is not None:
        if param_key not in load_net and 'params' in load_net:
            param_key = 'params'
            print('[INFO] Loading: params_ema 不存在, 使用 params')
        load_net = load_net[param_key]

    print(f'[INFO] 从 {load_path} 加载模型, param_key: [{param_key}]')

    # 移除 'module.' 前缀 (分布式训练遗留)
    for k, v in deepcopy(load_net).items():
        if k.startswith('module.'):
            load_net[k[7:]] = v
            load_net.pop(k)

    net.load_state_dict(load_net, strict=strict)


def preprocess_raw8(raw8, raw_pattern, black_level, white_level, ratio):
    """预处理 RAW8 数据

    步骤:
    1. 将 uint8 转换为 uint16 (扩展位深)
    2. 打包 Bayer 数据为 4 通道格式
    3. 归一化到 [0, 1] 范围
    4. 应用 ratio 数字增益

    Args:
        raw8: RAW8 数据 (H, W), dtype=uint8
        raw_pattern: Bayer 模式数组
        black_level: 黑电平值
        white_level: 白电平值
        ratio: 数字增益倍数

    Returns:
        torch.Tensor: 预处理后的数据 (1, 4, H//2, W//2)
    """
    # 将 RAW8 扩展为 uint16 (位深扩展)
    raw16 = raw8.astype(np.uint16)

    print(f'[INFO] 预处理 - 黑电平: {black_level}, 白电平: {white_level}, ratio: {ratio}')

    # 打包 Bayer 数据为 4 通道 (RGGB 格式)
    # pack_raw_bayer 输出: (4, H//2, W//2)
    raw_packed = pack_raw_bayer(raw16, raw_pattern)
    print(f'[INFO] 打包后形状: {raw_packed.shape}')

    # 构建黑/白电平张量 (用于每个通道)
    bl = np.array([black_level] * 4, dtype=np.float32).reshape(1, 4, 1, 1)
    wl = np.array([white_level] * 4, dtype=np.float32).reshape(1, 4, 1, 1)

    # 归一化: (raw - bl) / (wl - bl)
    raw_normalized = (raw_packed.astype(np.float32) - black_level) / (white_level - black_level)

    # 转换为 PyTorch 张量
    raw_tensor = torch.from_numpy(raw_normalized[np.newaxis]).contiguous()  # (1, 4, H//2, W//2)

    # 应用 ratio 数字增益
    raw_ratio = (raw_tensor * ratio).clamp(max=1.0)

    print(f'[INFO] 归一化后范围: [{raw_tensor.min().item():.4f}, {raw_tensor.max().item():.4f}]')
    print(f'[INFO] ratio后范围: [{raw_ratio.min().item():.4f}, {raw_ratio.max().item():.4f}]')

    return raw_ratio, bl, wl


def apply_white_balance(rgb, method='gray_world'):
    """应用白平衡校正

    Bayer RAW 图像不做白平衡会偏绿，因为 G 通道占一半像素且灵敏度最高。

    Args:
        rgb: RGB/BGR 图像 (H, W, 3)
        method: 白平衡方法
            - 'gray_world': 灰度世界假设，假设场景平均为灰度
            - 'max_rgb': 最大 RGB 方法

    Returns:
        np.ndarray: 白平衡后的图像
    """
    if method == 'gray_world':
        # 灰度世界白平衡: 假设场景平均颜色是灰色的
        # 计算每个通道的平均值
        avg_b = rgb[:, :, 0].mean()
        avg_g = rgb[:, :, 1].mean()
        avg_r = rgb[:, :, 2].mean()

        # 目标平均值 (三通道平均值的中值或平均值)
        avg_gray = (avg_b + avg_g + avg_r) / 3

        # 计算增益系数
        gain_b = avg_gray / avg_b if avg_b > 0 else 1.0
        gain_g = avg_gray / avg_g if avg_g > 0 else 1.0
        gain_r = avg_gray / avg_r if avg_r > 0 else 1.0

        print(f'[INFO] 白平衡 (灰度世界): B增益={gain_b:.2f}, G增益={gain_g:.2f}, R增益={gain_r:.2f}')

        # 应用增益
        rgb_balanced = rgb.copy().astype(np.float32)
        rgb_balanced[:, :, 0] = rgb_balanced[:, :, 0] * gain_b
        rgb_balanced[:, :, 1] = rgb_balanced[:, :, 1] * gain_g
        rgb_balanced[:, :, 2] = rgb_balanced[:, :, 2] * gain_r

    elif method == 'max_rgb':
        # 最大 RGB 方法: 将每个通道的最大值对齐
        max_b = rgb[:, :, 0].max()
        max_g = rgb[:, :, 1].max()
        max_r = rgb[:, :, 2].max()

        max_val = max(max_b, max_g, max_r)

        gain_b = max_val / max_b if max_b > 0 else 1.0
        gain_g = max_val / max_g if max_g > 0 else 1.0
        gain_r = max_val / max_r if max_r > 0 else 1.0

        print(f'[INFO] 白平衡 (最大RGB): B增益={gain_b:.2f}, G增益={gain_g:.2f}, R增益={gain_r:.2f}')

        rgb_balanced = rgb.copy().astype(np.float32)
        rgb_balanced[:, :, 0] = rgb_balanced[:, :, 0] * gain_b
        rgb_balanced[:, :, 1] = rgb_balanced[:, :, 1] * gain_g
        rgb_balanced[:, :, 2] = rgb_balanced[:, :, 2] * gain_r

    else:
        rgb_balanced = rgb

    # 裁剪到有效范围
    if rgb.dtype == np.uint8:
        rgb_balanced = np.clip(rgb_balanced, 0, 255).astype(np.uint8)
    else:
        rgb_balanced = np.clip(rgb_balanced, 0, 65535).astype(np.uint16)

    return rgb_balanced


def postprocess_raw_output(result, raw_pattern, bl, wl, black_level, white_level, output_bps=8, apply_wb=True, wb_method='gray_world'):
    """后处理网络输出

    步骤:
    1. 逆归一化: result * (wl - bl) + bl
    2. 解包 4 通道数据为完整 Bayer 图像
    3. Demosaic 转换为 RGB
    4. 应用白平衡 (可选)

    Args:
        result: 网络输出 torch.Tensor (1, 4, H//2, W//2)
        raw_pattern: Bayer 模式
        bl: 黑电平数组
        wl: 白电平数组
        output_bps: 输出位深 (8 或 16)
        apply_wb: 是否应用白平衡
        wb_method: 白平衡方法

    Returns:
        np.ndarray: RGB 图像 (H, W, 3), BGR 格式
    """
    # 确保输出在有效范围
    result = result.clamp(0, 1)

    # 逆归一化
    result_scaled = result * (white_level - black_level) + black_level

    # 转换为 numpy
    result_np = result_scaled.numpy()[0].astype(np.float32)

    # 解包为完整 Bayer 图像
    raw_depacked = depack_raw_bayer(result_np, raw_pattern)

    print(f'[INFO] 解包后形状: {raw_depacked.shape}')
    print(f'[INFO] 解包后范围: [{raw_depacked.min():.1f}, {raw_depacked.max():.1f}]')

    # Demosaic: 使用 cv2.COLOR_BayerBG2BGR (对应 BGGR 模式)
    # 需要将数据转换为 uint8 或 uint16
    if output_bps == 8:
        raw_for_demosaic = np.clip(raw_depacked, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(raw_for_demosaic, cv2.COLOR_BayerBG2BGR)
    else:
        raw_for_demosaic = np.clip(raw_depacked, 0, 65535).astype(np.uint16)
        rgb = cv2.cvtColor(raw_for_demosaic, cv2.COLOR_BayerBG2BGR)

    # 应用白平衡
    if apply_wb:
        rgb = apply_white_balance(rgb, method=wb_method)

    return rgb, raw_depacked


def create_comparison_visualization(original_rgb, denoised_rgb, ratio, save_path):
    """创建对比可视化

    Args:
        original_rgb: 原始图像 (ratio提亮后)
        denoised_rgb: 降噪后图像
        ratio: 数字增益倍数
        save_path: 保存路径
    """
    # 转换为显示格式
    if original_rgb.dtype == np.uint16:
        original_display = (original_rgb / 257).astype(np.uint8)
        denoised_display = (denoised_rgb / 257).astype(np.uint8)
    else:
        original_display = original_rgb
        denoised_display = denoised_rgb

    # 创建可视化图
    fig = plt.figure(figsize=(18, 8))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.05])

    # 原始图像
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(original_display, cv2.COLOR_BGR2RGB))
    ax1.set_title(f'Original (Ratio={ratio}x)', fontsize=14, fontweight='bold')
    ax1.axis('off')

    # 降噪图像
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(denoised_display, cv2.COLOR_BGR2RGB))
    ax2.set_title('Denoised Output', fontsize=14, fontweight='bold')
    ax2.axis('off')

    # 差异图
    ax3 = fig.add_subplot(gs[0, 2])
    diff = cv2.absdiff(original_display, denoised_display)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    im = ax3.imshow(diff_gray, cmap='hot', aspect='auto')
    ax3.set_title('Difference\n(Noise Removed)', fontsize=12, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.suptitle('RAW8 Image Denoising Comparison', fontsize=16, fontweight='bold', y=1.02)

    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f'[INFO] 对比可视化已保存: {save_path}')


def print_model_info(net, model_name='Model', input_shape=(1, 4, 256, 256)):
    """打印模型参数信息"""
    print(f'\n{"="*60}')
    print(f'{model_name} 参数统计:')
    print(f'{"="*60}')

    if isinstance(net, RepNRBase):
        base_params = sum(p.numel() for p in net.base_module.parameters())
        repnr_params = sum(p.numel() for p in net.repnr_module.parameters())
        total_params = base_params + repnr_params

        print(f'  模型类型: RepNRBase')
        print(f'  base_module 参数量: {base_params:,d}')
        print(f'  repnr_module 参数量: {repnr_params:,d}')
        print(f'  总参数量: {total_params:,d}')
    else:
        total_params = sum(p.numel() for p in net.parameters())
        print(f'  总参数量: {total_params:,d}')

    print(f'{"="*60}\n')


def get_device():
    """获取可用设备"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


# ============== 主函数 ==============

@torch.no_grad()
def main():
    print('='*60)
    print('RAW8 自定义图像降噪处理')
    print('='*60)

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 读取 RAW8 bin 文件
    print('\n[步骤 1] 读取 RAW8 bin 文件...')
    raw8 = load_raw8_bin(BIN_FILE_PATH, WIDTH, HEIGHT)

    # 2. 构建网络
    print('\n[步骤 2] 构建网络...')
    opt_dict = yaml_load(NETWORK_CONFIG)
    network_g = build_network(opt_dict['network_g'])

    # 检查是否需要构建 RepNR 架构
    # 模型权重包含 align_weights，需要 RepNR 架构
    if 'repnr_opt' in opt_dict:
        print('[INFO] 构建 RepNR 架构...')
        repnr_opt = opt_dict['repnr_opt']
        network_g = build_repnr_arch_from_base(network_g, **repnr_opt)

    # 3. 加载模型权重
    print('\n[步骤 3] 加载模型权重...')
    load_network(network_g, MODEL_PATH, param_key='params')

    # 打印模型信息
    input_shape = (1, 4, HEIGHT // 2, WIDTH // 2)
    print_model_info(network_g, '降噪网络', input_shape)

    # 4. 移动模型到设备
    device = get_device()
    print(f'\n[INFO] 使用设备: {device}')
    network_g = network_g.to(device)
    network_g.eval()

    # 5. 预处理 RAW 数据
    print('\n[步骤 4] 预处理 RAW 数据...')
    im_input, bl, wl = preprocess_raw8(
        raw8, RAW_PATTERN_BGGR, BLACK_LEVEL, WHITE_LEVEL, RATIO
    )

    # 保存原始图像 (ratio提亮后)
    # 直接从归一化数据恢复，并应用白平衡
    original_raw = (im_input.cpu().numpy()[0] * (WHITE_LEVEL - BLACK_LEVEL) + BLACK_LEVEL)
    original_raw_depacked = depack_raw_bayer(original_raw.astype(np.float32), RAW_PATTERN_BGGR)
    original_raw_uint8 = np.clip(original_raw_depacked, 0, 255).astype(np.uint8)
    original_rgb_no_wb = cv2.cvtColor(original_raw_uint8, cv2.COLOR_BayerBG2BGR)

    # 对原始图像应用白平衡
    original_rgb = apply_white_balance(original_rgb_no_wb, method='gray_world')

    # 6. 模型推理
    print('\n[步骤 5] 模型推理...')
    im_input = im_input.to(device)
    result = network_g(im_input)
    result = result.cpu()

    # 检查输出有效性
    if torch.isnan(result).any():
        print('[警告] 模型输出包含 NaN 值!')
        result = torch.nan_to_num(result, nan=0.0)

    print(f'[INFO] 模型输出范围: [{result.min().item():.4f}, {result.max().item():.4f}]')

    # 7. 后处理 (包含白平衡)
    print('\n[步骤 6] 后处理...')
    denoised_rgb, denoised_raw = postprocess_raw_output(
        result, RAW_PATTERN_BGGR, bl, wl, BLACK_LEVEL, WHITE_LEVEL,
        output_bps=8, apply_wb=True, wb_method='gray_world'
    )

    # 8. 保存结果
    print('\n[步骤 7] 保存结果...')

    # 保存原始 RAW 灰度图
    raw_gray_path = os.path.join(OUTPUT_DIR, 'raw8_original_gray.png')
    cv2.imwrite(raw_gray_path, raw8)
    print(f'[保存] RAW 灰度图: {raw_gray_path}')

    # 保存原始 RGB (ratio提亮后)
    original_rgb_path = os.path.join(OUTPUT_DIR, 'original_ratio70.png')
    cv2.imwrite(original_rgb_path, original_rgb)
    print(f'[保存] 原始 RGB: {original_rgb_path}')

    # 保存降噪 RGB
    denoised_rgb_path = os.path.join(OUTPUT_DIR, 'denoised_ratio70.png')
    cv2.imwrite(denoised_rgb_path, denoised_rgb)
    print(f'[保存] 降噪 RGB: {denoised_rgb_path}')

    # 保存降噪 RAW
    denoised_raw_path = os.path.join(OUTPUT_DIR, 'denoised_raw.png')
    cv2.imwrite(denoised_raw_path, np.clip(denoised_raw, 0, 255).astype(np.uint8))
    print(f'[保存] 降噪 RAW: {denoised_raw_path}')

    # 保存对比可视化
    comparison_path = os.path.join(OUTPUT_DIR, 'comparison.png')
    create_comparison_visualization(original_rgb, denoised_rgb, RATIO, comparison_path)

    print('\n' + '='*60)
    print('处理完成!')
    print('='*60)
    print(f'\n输出文件目录: {OUTPUT_DIR}')
    print('输出文件列表:')
    print(f'  - {raw_gray_path}       (原始 RAW 灰度)')
    print(f'  - {original_rgb_path}   (原始 RGB, ratio={RATIO}x)')
    print(f'  - {denoised_rgb_path}   (降噪 RGB)')
    print(f'  - {denoised_raw_path}   (降噪 RAW)')
    print(f'  - {comparison_path}     (对比可视化)')
    print('='*60)


if __name__ == '__main__':
    main()