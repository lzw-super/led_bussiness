"""
RAW图像预处理、保存与ONNX推理测试脚本

功能：
1. 读取RAW图像并进行预处理
2. 将RAW图像resize到指定尺寸 (默认 packed后 640x360, 即 RAW 1280x720)
3. 只保存预处理后的网络输入 (1, 4, H, W) 为 npz 格式文件
4. 加载 npz 文件，使用 ONNX 模型推理
5. 后处理：重新读取原始RAW获取元数据，输出resize后尺寸的RGB图像

使用方法：
# 完整流程
python scripts/preprocess_and_onnx_test.py \
    --raw_path /path/to/raw.dng \
    --target_height 640 --target_width 360 \
    --ratio 70.0 \
    --onnx_path model.onnx \
    --save_comparison

# 仅预处理并保存
python scripts/preprocess_and_onnx_test.py --mode preprocess --raw_path /path/to/raw.dng

# 仅加载npz推理
python scripts/preprocess_and_onnx_test.py --mode inference --load_npy_path output/preprocessed.npz
"""

import rawpy
import numpy as np
import cv2
import os
import argparse
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from led.data.raw_utils import pack_raw_bayer, depack_raw_bayer


def read_raw_and_resize(raw_path, target_height, target_width, ratio=1.0):
    """读取RAW图像，resize到目标尺寸并预处理

    Args:
        raw_path: RAW图像路径
        target_height: 目标高度（packed后的高度，RAW高度=target_height*2）
        target_width: 目标宽度（packed后的宽度，RAW宽度=target_width*2）
        ratio: 数字增益倍数

    Returns:
        dict: 只包含网络输入和必要元数据的字典

    流程（关键修复：先pack再resize，避免破坏Bayer 2x2模式对齐）：
        1. 读取RAW -> 原始尺寸 (H_raw, W_raw)
        2. pack原始Bayer -> (4, H_raw/2, W_raw/2)  ← 在原始尺寸pack，保证RGGB语义正确
        3. 对4个通道分别resize -> (4, target_height, target_width)  ← 每通道独立缩放
        4. 归一化 + 增益 -> (1, 4, target_height, target_width)

    注意：之前的错误流程是先对2D Bayer CFA做resize再pack，
    cv2.resize会破坏Bayer 2x2模式对齐，导致pack出的4个通道RGGB语义错位，
    最终在demosaic+白平衡时引起物体粉色偏色。
    """
    print(f'读取RAW文件: {raw_path}')
    raw = rawpy.imread(raw_path)

    # 获取原始RAW图像
    raw_vis = raw.raw_image_visible.copy()
    raw_pattern = raw.raw_pattern.copy()
    original_shape = raw_vis.shape

    print(f'  原始RAW尺寸: {original_shape}')

    # 获取黑白电平
    black_level = np.array(raw.black_level_per_channel, dtype=np.float32).reshape(1, 4, 1, 1)
    if raw.camera_white_level_per_channel is not None:
        white_level = np.array(raw.camera_white_level_per_channel, dtype=np.float32)
    else:
        white_level = np.array(raw.white_level, dtype=np.float32)
    if white_level.size == 1:
        white_level = white_level.repeat(4, 0)
    white_level = white_level.reshape(1, 4, 1, 1)

    # 关键修复：先在原始尺寸pack，保证Bayer模式RGGB语义正确
    raw_packed_orig = pack_raw_bayer(raw_vis, raw_pattern)
    print(f'  原始packed尺寸: {raw_packed_orig.shape}')

    # 对4个通道分别resize到目标尺寸（每通道独立缩放，不破坏通道间语义）
    raw_packed = np.zeros((4, target_height, target_width), dtype=np.uint16)
    for c in range(4):
        raw_packed[c] = cv2.resize(
            raw_packed_orig[c].astype(np.float32),
            (target_width, target_height),
            interpolation=cv2.INTER_NEAREST
        ).astype(np.uint16)

    print(f'  resize后packed尺寸: {raw_packed.shape}')

    # 归一化并应用增益
    # raw_packed: (4, H, W) -> (1, 4, H, W)
    raw_packed = np.float32(raw_packed)[np.newaxis]
    raw_packed = (raw_packed - black_level) / (white_level - black_level)
    raw_packed = (raw_packed * ratio).clip(max=1.0)

    print(f'  网络输入尺寸: {raw_packed.shape}')

    # 只保存网络输入和必要的元数据（后处理时重新读取RAW）
    result = {
        'im': raw_packed,             # 预处理后的输入 (1, 4, target_H, target_W) - 网络输入
        'raw_path': raw_path,         # 原始RAW文件路径（用于后处理时重新读取）
        'target_height': target_height,  # packed后的高度
        'target_width': target_width,    # packed后的宽度
        'ratio': ratio,               # 数字增益（用于记录）
    }

    raw.close()
    return result


def save_preprocessed_data(data_dict, save_path, save_dtype='uint8', save_separate_npy=True):
    """保存预处理数据为npz文件

    Args:
        data_dict: 预处理数据字典
        save_path: npz文件保存路径
        save_dtype: 图像数据保存的dtype，支持 'float32' 或 'uint8'
            - float32: 保持原始精度
            - uint8: 转换为uint8节省空间（值范围0-255，加载时需除以255.0还原）
        save_separate_npy: 是否将图像数据额外单独保存为npy文件
    """
    print(f'保存预处理数据: {save_path}')
    print(f'  保存dtype: {save_dtype}')

    # 构建保存用的数据字典，避免修改原始数据
    save_dict = {}
    im_data = data_dict['im']

    if save_dtype == 'uint8':
        # float32 [0,1] -> uint8 [0,255]
        im_data = (im_data * 255.0).clip(0, 255).astype(np.uint8)

    save_dict['im'] = im_data
    save_dict['save_dtype'] = save_dtype  # 记录保存时的dtype，加载时用于判断是否需要还原

    # 复制其余元数据
    for key in data_dict:
        if key != 'im':
            save_dict[key] = data_dict[key]

    np.savez(save_path, **save_dict)

    file_size = os.path.getsize(save_path) / (1024 * 1024)
    print(f'  npz文件大小: {file_size:.2f} MB')
    print(f'  包含的键: {list(save_dict.keys())}')
    print(f'  输入形状: {im_data.shape}, dtype: {im_data.dtype}')

    # 将图像数据单独保存为npy文件
    if save_separate_npy:
        # 从save_path推导npy路径，如 output/preprocessed.npz -> output/preprocessed_im.npy
        npy_path = save_path.replace('.npz', '_im.npy')
        np.save(npy_path, im_data)
        npy_size = os.path.getsize(npy_path) / (1024 * 1024)
        print(f'  图像数据已单独保存: {npy_path}')
        print(f'  npy文件大小: {npy_size:.2f} MB')

    return save_path


def load_preprocessed_data(load_path):
    """加载预处理数据，自动将uint8还原为float32"""
    print(f'加载预处理数据: {load_path}')

    data = np.load(load_path, allow_pickle=True)

    print(f'  包含的键: {list(data.keys())}')
    print(f'  输入形状: {data["im"].shape}, dtype: {data["im"].dtype}')

    # 如果保存时为uint8，还原为float32 [0,1]
    if 'save_dtype' in data and str(data['save_dtype']) == 'uint8' and data['im'].dtype == np.uint8:
        data_dict = dict(data)
        data_dict['im'] = data['im'].astype(np.float32) / 255.0
        print(f'  已将uint8还原为float32，范围: [{data_dict["im"].min():.4f}, {data_dict["im"].max():.4f}]')
        return data_dict

    return data


def onnx_inference(onnx_path, input_data):
    """使用ONNX模型进行推理"""
    import onnxruntime as ort

    print(f'ONNX推理: {onnx_path}')

    session = ort.InferenceSession(onnx_path)

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print(f'  输入名称: {input_name}')
    print(f'  输出名称: {output_name}')
    print(f'  输入形状: {input_data.shape}')

    output = session.run([output_name], {input_name: input_data})[0]

    print(f'  输出形状: {output.shape}')
    print(f'  输出范围: [{output.min():.4f}, {output.max():.4f}]')

    return output


def postprocess_resize_output(raw_path, output, target_height, target_width, ratio=1.0, output_bps=16):
    """对resize后的输出进行后处理

    核心修复：不能直接对 depacked 2D Bayer 数据做 cv2.resize，因为非整数倍缩放
    会破坏 2x2 Bayer 模式的像素对齐，导致 demosaic 时颜色通道错位（粉色偏色）。

    正确做法：对 4 个 packed 通道分别 resize 回原始 RAW 的 packed 尺寸，再 depack。
    这样每个通道独立缩放，Bayer 交错关系在 depack 时正确恢复。

    参考image_process_sub.py的postprocess逻辑。

    Args:
        raw_path: 原始RAW文件路径（用于获取元数据）
        output: 模型输出 (1, 4, target_H, target_W)
        target_height: packed后的高度
        target_width: packed后的宽度
        ratio: 数字增益（用于信息显示）
        output_bps: 输出位深度

    Returns:
        rgb: RGB图像，BGR格式
    """
    print('后处理...')

    # 重新读取原始RAW文件获取元数据
    print(f'  重新读取RAW文件获取元数据: {raw_path}')
    raw = rawpy.imread(str(raw_path))

    # 获取黑白电平
    black_level = np.array(raw.black_level_per_channel, dtype=np.float32).reshape(1, 4, 1, 1)
    if raw.camera_white_level_per_channel is not None:
        white_level = np.array(raw.camera_white_level_per_channel, dtype=np.float32)
    else:
        white_level = np.array(raw.white_level, dtype=np.float32)
    if white_level.size == 1:
        white_level = white_level.repeat(4, 0)
    white_level = white_level.reshape(1, 4, 1, 1)

    raw_pattern = raw.raw_pattern.copy()

    # 输出格式: (1, 4, H, W) -> (4, H, W)
    output = output[0]

    # 反归一化（与image_process_sub.py的postprocess一致）
    output = output[np.newaxis]  # (1, 4, H, W)
    output = output * (white_level - black_level) + black_level
    output = output[0]  # (4, target_H, target_W)

    print(f'  反归一化后范围: [{output.min():.1f}, {output.max():.1f}]')

    # 关键修复：对4个packed通道分别resize回原始RAW的packed尺寸，再depack
    # 这样Bayer模式的2x2对齐在depack时正确恢复，避免demosaic偏色
    output_uint16 = output.astype(np.uint16)
    original_shape = raw.raw_image_visible.shape
    original_packed_h = original_shape[0] // 2
    original_packed_w = original_shape[1] // 2

    output_resized = np.zeros((4, original_packed_h, original_packed_w), dtype=np.uint16)
    for c in range(4):
        output_resized[c] = cv2.resize(
            output_uint16[c],
            (original_packed_w, original_packed_h),
            interpolation=cv2.INTER_NEAREST
        )

    print(f'  packed通道resize: ({target_height}, {target_width}) -> ({original_packed_h}, {original_packed_w})')

    # Depack到原始RAW尺寸 — Bayer模式对齐正确
    output_depacked = depack_raw_bayer(output_resized, raw_pattern)
    print(f'  解包后尺寸: {output_depacked.shape}')

    # 写入RAW对象
    raw.raw_image_visible[:] = output_depacked

    # 后处理（demosaic、白平衡等）
    rgb = raw.postprocess(
        use_camera_wb=True,
        half_size=False,
        no_auto_bright=True,
        output_bps=output_bps
    )

    # 转换为BGR
    rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    raw.close()

    print(f'  RGB输出尺寸: {rgb.shape}')
    print(f'  RGB输出范围: [{rgb.min()}, {rgb.max()}]')

    return rgb


def create_visualization(original_rgb, denoised_rgb, filename, ratio, save_path):
    """创建对比可视化图像"""
    # 转换为uint8用于显示
    if original_rgb.dtype == np.uint16:
        original_display = (original_rgb / 257).astype(np.uint8)
    else:
        original_display = original_rgb

    if denoised_rgb.dtype == np.uint16:
        denoised_display = (denoised_rgb / 257).astype(np.uint8)
    else:
        denoised_display = denoised_rgb

    # 创建图像
    fig = plt.figure(figsize=(18, 8))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.05])

    # 原始图像
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(original_display, cv2.COLOR_BGR2RGB))
    ax1.set_title(f'Original (Ratio={ratio:.1f}x)', fontsize=14, fontweight='bold')
    ax1.axis('off')

    # 降噪图像
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(denoised_display, cv2.COLOR_BGR2RGB))
    ax2.set_title('ONNX Denoised', fontsize=14, fontweight='bold')
    ax2.axis('off')

    # 差异图
    ax3 = fig.add_subplot(gs[0, 2])
    diff = cv2.absdiff(original_display, denoised_display)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    im = ax3.imshow(diff_gray, cmap='hot', aspect='auto')
    ax3.set_title('Difference', fontsize=12, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.suptitle(f'File: {filename} (Resize Output)', fontsize=16, fontweight='bold', y=1.02)
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f'可视化保存: {save_path}')


def safe_imwrite(path, img, debug_name='image'):
    """安全地保存图像"""
    if img is None:
        print(f'  [Warning] {debug_name} is None')
        return False

    if np.isnan(img).any():
        print(f'  [Warning] {debug_name} contains NaN, replacing with 0')
        img = np.nan_to_num(img, nan=0.0)

    if np.isinf(img).any():
        print(f'  [Warning] {debug_name} contains Inf, clipping...')
        img = np.nan_to_num(img, posinf=65535, neginf=0)

    if img.dtype == np.float32 or img.dtype == np.float64:
        img = np.clip(img, 0, 65535).astype(np.uint16)

    success = cv2.imwrite(path, img)
    if success:
        print(f'保存成功: {path}')
    else:
        print(f'  [Error] Failed to save {debug_name}')
    return success


def main():
    parser = argparse.ArgumentParser(
        description='RAW图像预处理、保存与ONNX推理测试（仅保存网络输入）'
    )

    # 模式选择
    parser.add_argument('--mode', type=str, choices=['preprocess', 'inference', 'all'],
                        default='all', help='运行模式')

    # 预处理参数
    parser.add_argument('--raw_path', type=str,
                        default='/home/shared_files/datasets/led/test_raw/mydata/30_2.dng',
                        help='RAW图像路径')
    parser.add_argument('--save_npy_path', type=str, default='output/preprocessed.npz',
                        help='保存预处理数据的路径')
    parser.add_argument('--target_height', type=int, default=640,
                        help='目标高度（packed后的高度）')
    parser.add_argument('--target_width', type=int, default=360,
                        help='目标宽度（packed后的宽度）')
    parser.add_argument('--ratio', type=float, default=70.0, help='数字增益倍数')

    # 推理参数
    parser.add_argument('--load_npy_path', type=str, default=None,
                        help='加载预处理数据的路径')
    parser.add_argument('--onnx_path', type=str,
                        default='experiments/norepnr_Tiny_LED_Pretrain_16_200k_100-300_crop128_512/models/net_g_215096.onnx',
                        help='ONNX模型路径')
    parser.add_argument('--save_result_path', type=str, default='output/denoised.png',
                        help='保存降噪结果的路径')
    parser.add_argument('--save_original_path', type=str, default='output/original.png',
                        help='保存原始图像的路径')
    parser.add_argument('--save_comparison', action='store_true',
                        help='保存对比可视化')
    parser.add_argument('--comparison_path', type=str, default='output/comparison.png',
                        help='对比可视化保存路径')
    parser.add_argument('--output_bps', type=int, default=16, choices=[8, 16],
                        help='输出位深度')
    parser.add_argument('--save_dtype', type=str, default='uint8', choices=['float32', 'uint8'],
                        help='图像数据保存的dtype，uint8节省空间，float32保持原始精度')
    parser.add_argument('--save_separate_npy', action='store_true', default=True,
                        help='是否将图像数据单独保存为npy文件（默认开启）')
    parser.add_argument('--no_separate_npy', action='store_true',
                        help='不将图像数据单独保存为npy文件')

    args = parser.parse_args()

    print('='*60)
    print('RAW图像预处理与ONNX推理测试')
    print('='*60)

    # 确保输出目录存在
    output_dir = os.path.dirname(args.save_npy_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # 模式1: 预处理
    if args.mode in ['preprocess', 'all']:
        print('\n[步骤1] 预处理RAW图像')

        data_dict = read_raw_and_resize(
            args.raw_path,
            target_height=args.target_height,
            target_width=args.target_width,
            ratio=args.ratio
        )

        save_preprocessed_data(
            data_dict, args.save_npy_path,
            save_dtype=args.save_dtype,
            save_separate_npy=not args.no_separate_npy
        )

    # 模式2: ONNX推理
    if args.mode in ['inference', 'all']:
        print('\n[步骤2] ONNX推理与后处理')

        npy_path = args.load_npy_path if args.load_npy_path else args.save_npy_path
        data = load_preprocessed_data(npy_path)

        # 从npz获取参数
        raw_path = str(data['raw_path'])
        target_height = int(data['target_height'])
        target_width = int(data['target_width'])
        ratio = float(data['ratio'])

        # ONNX推理
        input_data = data['im']
        output = onnx_inference(args.onnx_path, input_data)

        # 检查异常值
        if np.isnan(output).any():
            print(f'  [Warning] 输出包含NaN，替换为0')
            output = np.nan_to_num(output, nan=0.0)
        if np.isinf(output).any():
            print(f'  [Warning] 输出包含Inf，裁剪')
            output = np.nan_to_num(output, posinf=1.0, neginf=0.0)

        # 裁剪到有效范围
        output = np.clip(output, 0, 1)

        # 后处理（重新读取RAW获取元数据）
        rgb_denoised = postprocess_resize_output(
            raw_path, output, target_height, target_width, ratio, args.output_bps
        )

        # 保存降噪结果
        safe_imwrite(args.save_result_path, rgb_denoised, 'denoised')

        # 对比可视化
        if args.save_comparison:
            # 原始输入的后处理（未经过模型）
            original_output = input_data
            rgb_original = postprocess_resize_output(
                raw_path, original_output, target_height, target_width, ratio, args.output_bps
            )

            # 保存原始图像
            safe_imwrite(args.save_original_path, rgb_original, 'original')

            # 创建对比可视化
            filename = os.path.splitext(os.path.basename(raw_path))[0]
            create_visualization(rgb_original, rgb_denoised, filename, ratio, args.comparison_path)

    print('\n' + '='*60)
    print('处理完成!')
    print('='*60)


if __name__ == '__main__':
    main()