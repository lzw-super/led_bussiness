"""
RAW图像切分预处理脚本

功能：将大尺寸RAW图像切分成多个固定尺寸的小块（patches），用于训练数据集准备

输入：RAW图像文件（如 .ARW, .DNG 等）
输出：npz格式的切块文件，包含：
  - im: 切分后的RAW图像数据 (4, crop_size, crop_size)
  - wb: 白平衡系数
  - ccm: 颜色转换矩阵
  - black_level: 黑电平
  - white_level: 白电平

使用示例：
    python extract_bayer_subimages_with_metadata_annotated.py \
        --data-path datasets/ICCV23-LED/Sony/long \
        --save-path datasets/ICCV23-LED/Sony_train_long_patches \
        --suffix .ARW \
        --crop-size 512 \
        --step 256 \
        --n-thread 8

作者：LED项目
"""

from multiprocessing import Pool
import numpy as np
import os
from os import path as osp
from tqdm import tqdm
import rawpy
from glob import glob
from led.utils.process import raw2rgb_v2
from torchvision.utils import save_image
import torch
import argparse


def main():
    """主函数：解析命令行参数并调用切分函数"""

    # ============================================================
    # 参数解析
    # ============================================================
    parser = argparse.ArgumentParser(description='RAW图像切块预处理脚本')

    # 必需参数
    parser.add_argument('--data-path', type=str,
                        help='输入数据集路径，包含RAW图像的文件夹')
    parser.add_argument('--save-path', type=str,
                        help='输出路径，保存切分后npz文件的文件夹')
    parser.add_argument('--suffix', type=str,
                        help='RAW图像文件后缀，如 .ARW, .DNG, .NEF 等')

    # 可选参数
    parser.add_argument('--save-image', default='', type=str,
                        help='是否保存可视化RGB图像用于验证。空字符串表示不保存，'
                             '指定路径则保存对应的jpg图像')
    parser.add_argument('--n-thread', default=4, type=int,
                        help='多线程处理数量，默认4线程')
    parser.add_argument('--crop-size', default=512, type=int,
                        help='切块大小，默认512×512。注意：实际输出尺寸为 (crop_size/2)×(crop_size/2)，'
                             '因为Bayer阵列会被pack成4通道')
    parser.add_argument('--step', default=512, type=int,
                        help='切块步长。step < crop_size 时切块会有重叠，增加样本数量')
    parser.add_argument('--thresh-size', default=512, type=int,
                        help='边界阈值。当图像边缘剩余部分大于此值时，额外切一块')

    args = parser.parse_args()

    # 构建配置字典
    opt = {}
    opt['n_thread'] = args.n_thread
    opt['save_image'] = args.save_image
    opt['suffix'] = args.suffix
    opt['input_folder'] = f'{args.data_path}'
    opt['save_folder'] = f'{args.save_path}'
    opt['crop_size'] = args.crop_size
    opt['step'] = args.step
    opt['thresh_size'] = args.thresh_size

    # 执行切分
    extract_subimages(opt)


def extract_subimages(opt):
    """切分图像的主控制函数

    Args:
        opt (dict): 配置字典，包含：
            - input_folder (str): 输入文件夹路径
            - save_folder (str): 输出文件夹路径
            - n_thread (int): 线程数
            - suffix (str): 文件后缀
            - crop_size (int): 切块大小
            - step (int): 切块步长
            - thresh_size (int): 边界阈值
    """
    input_folder = opt['input_folder']
    save_folder = opt['save_folder']
    suffix = opt['suffix']

    # 创建输出目录
    if not osp.exists(save_folder):
        os.makedirs(save_folder)
        print(f'mkdir {save_folder} ...')

    # 获取所有RAW图像路径
    img_list = list(sorted(glob(f'{input_folder}/*{suffix}')))
    print(f'找到 {len(img_list)} 个RAW图像文件')

    # 多线程处理进度条
    pbar = tqdm(total=len(img_list), unit='image', desc='Extract')
    pool = Pool(opt['n_thread'])

    # 异步处理每个图像
    for idx, path in enumerate(img_list):
        pool.apply_async(worker, args=(path, opt), callback=lambda arg: pbar.update(1))

    # 等待所有线程完成
    pool.close()
    pool.join()
    pbar.close()
    print('All processes done.')


def pack_raw_bayer(raw: np.ndarray, raw_pattern: np.ndarray):
    """将Bayer阵列打包成4通道图像

    Bayer阵列格式（RGGB示例）：
        R  G  R  G
        G  B  G  B
        R  G  R  G
        G  B  G  B

    打包后4通道格式 (H/2, W/2)：
        Channel 0: R 位置像素
        Channel 1: G1 位置像素 (Bayer第一行的G)
        Channel 2: B 位置像素
        Channel 3: G2 位置像素 (Bayer第二行的G)

    Args:
        raw (np.ndarray): 原始RAW图像，形状 (H, W)
        raw_pattern (np.ndarray): Bayer模式，形状 (2, 2)，标识每个位置的像素颜色
                                  0=R, 1=G, 2=B, 3=G

    Returns:
        np.ndarray: 打包后的4通道图像，形状 (4, H/2, W/2)
    """
    # 检查是否为Bayer格式
    if raw_pattern.size > 4 or raw_pattern.max() > 3:
        return None

    # 获取各颜色通道在Bayer阵列中的位置
    R = np.where(raw_pattern == 0)   # R像素位置
    G1 = np.where(raw_pattern == 1)  # G1像素位置
    B = np.where(raw_pattern == 2)   # B像素位置
    G2 = np.where(raw_pattern == 3)  # G2像素位置

    H, W = raw.shape

    # 确保尺寸为偶数（Bayer阵列是2x2重复）
    if H % 2 == 1:
        H -= 1
    if W % 2 == 1:
        W -= 1

    # 按Bayer模式提取各通道像素并堆叠
    # 步长为2，因为每隔一个像素取一个同色像素
    out = np.stack((
        raw[R[0][0]:H:2,  R[1][0]:W:2],   # R通道
        raw[G1[0][0]:H:2, G1[1][0]:W:2],  # G1通道
        raw[B[0][0]:H:2,  B[1][0]:W:2],   # B通道
        raw[G2[0][0]:H:2, G2[1][0]:W:2]   # G2通道
    ), axis=0).astype(np.uint16)

    return out


def readimg(path):
    """读取RAW图像文件并提取元数据

    Args:
        path (str): RAW图像文件路径

    Returns:
        tuple: (img, wb, cam2rgb, black_level, white_level)
            - img: 打包后的4通道RAW图像 (4, H/2, W/2)
            - wb: 白平衡系数 (4,) - 四通道的增益值，已归一化使G=1
            - cam2rgb: 相机到RGB的颜色转换矩阵 (3, 3)
            - black_level: 黑电平 (4, 1, 1) - 暗电流噪声基底
            - white_level: 白电平 (4, 1, 1) - ADC饱和值
    """
    raw = rawpy.imread(path)

    # 检查是否为Bayer格式（Stack类型是多帧合成，不支持）
    if raw.raw_type == rawpy.RawType.Stack:
        return None, None

    # 提取RAW图像数据
    raw_vis = raw.raw_image_visible.copy()  # 可见区域的RAW数据
    raw_pattern = raw.raw_pattern            # Bayer模式

    # 提取元数据
    wb = np.array(raw.camera_whitebalance).copy()  # 相机白平衡系数 (R, G, B, G)
    wb /= wb[1]  # 归一化：以G通道为基准，使 wb = [R/G, 1, B/G, 1]

    cam2rgb = np.array(raw.rgb_camera_matrix[:3, :3]).copy()  # 颜色转换矩阵

    black_level = np.array(raw.black_level_per_channel).reshape(4, 1, 1)  # 黑电平

    # 白电平（处理某些相机返回单个值的情况）
    white_level = np.array(raw.camera_white_level_per_channel)
    if (white_level == None).any():
        white_level = np.array(raw.white_level)
    if white_level.size == 1:
        white_level = white_level.repeat(4, 0)
    white_level = white_level.reshape(4, 1, 1)

    raw.close()

    # 打包Bayer阵列并返回
    return pack_raw_bayer(raw_vis, raw_pattern), wb, cam2rgb, black_level, white_level


def cvt_metadata(metadata):
    """将元数据转换为字典格式用于npz保存

    Args:
        metadata (tuple): (wb, cam2rgb, black_level, white_level)

    Returns:
        dict: 可直接用于 np.savez() 的关键字参数字典
    """
    return {
        'wb': metadata[0],           # 白平衡
        'ccm': metadata[1],          # 颜色转换矩阵 (Color Correction Matrix)
        'black_level': metadata[2],  # 黑电平
        'white_level': metadata[3],  # 白电平
    }


def worker(path, opt):
    """工作函数：处理单个RAW图像文件

    这是多线程的实际执行单元，负责：
    1. 读取RAW图像
    2. 按步长切分成多个patch
    3. 保存为npz格式

    Args:
        path (str): RAW图像文件路径
        opt (dict): 配置字典

    Returns:
        str: 处理状态信息
    """
    crop_size = opt['crop_size']
    step = opt['step']

    # 确保crop_size和step都是偶数（Bayer阵列是2x2单元）
    assert step % 2 == 0 and crop_size % 2 == 0

    thresh_size = opt['thresh_size']
    img_name, extension = osp.splitext(osp.basename(path))

    # 读取RAW图像和元数据
    img, *metadata = readimg(path)
    if img is None:
        return f'Processing {img_name} failed! (not a Bayer RAW)'

    # 可选：保存可视化RGB图像用于验证
    if opt.get('save_image', '') != '':
        rgb = raw2rgb_v2(
            ((img.astype('float32') - metadata[2]) / (metadata[3] - metadata[2])).clip(0, 1),
            metadata[0], metadata[1]
        )
        save_image(torch.from_numpy(rgb[None]), f'{opt["save_image"]}/{img_name}.jpg')

    # ============================================================
    # 计算切分位置
    # ============================================================
    h, w = img.shape[-2:]  # 图像尺寸 (已pack成4通道，尺寸是原图一半)

    # 计算高度方向的切分位置
    h_space = np.arange(0, h - crop_size + 1, step)
    # 如果边缘剩余部分大于阈值，额外切一块
    if h - (h_space[-1] + crop_size) > thresh_size:
        h_space = np.append(h_space, h - crop_size)

    # 计算宽度方向的切分位置
    w_space = np.arange(0, w - crop_size + 1, step)
    # 如果边缘剩余部分大于阈值，额外切一块
    if w - (w_space[-1] + crop_size) > thresh_size:
        w_space = np.append(w_space, w - crop_size)

    # ============================================================
    # 切分并保存
    # ============================================================
    index = 0
    for x in h_space:
        for y in w_space:
            index += 1

            # 切取patch
            cropped_img = img[:, x:x + crop_size, y:y + crop_size]
            cropped_img = np.ascontiguousarray(cropped_img)  # 确保内存连续

            # 保存为npz格式
            np.savez(
                osp.join(opt['save_folder'], f'{img_name}_s{index:03d}{extension}'),
                im=cropped_img,
                **cvt_metadata(metadata)
            )

    process_info = f'Processing {img_name} ... -> {index} patches'
    return process_info


if __name__ == '__main__':
    main()