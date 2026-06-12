#!/usr/bin/env python3
"""将 pairs-12 中的 clean RAW10 bin 解析、切分、增强为 RAWGTDataset 可读的 npz。

用途:在 10 位 sensor 预训练权重基础上,使用少量真实 GT 配合虚拟相机噪声做再训练。
仅使用 clean(GT) 文件,noisy 文件由训练流程中的 noise_g 在线生成。

数据增强(离线):
- 滑窗裁剪(默认 packed 后 240x320,对应原 RAW 480x640)
- 水平翻转 / 垂直翻转 / 180° 旋转
  这三种几何变换在 RGGB packed 4 通道上保持 Bayer 通道含义不变,
  因为每个通道是独立平面,空间翻转不会改变 R/G1/B/G2 的语义。
  注意:**不使用 90°/270° 旋转**,这会破坏 Bayer 排列。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np


# 与 scripts/prepare_raw10_pairs12_finetune.py 保持一致
RAW_PATTERN_RGGB = np.array([[0, 1], [3, 2]], dtype=np.int64)
DEFAULT_CCM = np.array(
    [
        [1.9712269, -0.6789218, -0.29230508],
        [-0.29104823, 1.748401, -0.45735288],
        [0.02051281, -0.5380369, 1.5175241],
    ],
    dtype=np.float32,
)


def unpack_raw10_mipi(bin_path: Path, width: int, height: int) -> np.ndarray:
    """解 MIPI RAW10 打包: 每 5 字节存 4 个 10-bit 像素。"""
    buf = np.fromfile(bin_path, dtype=np.uint8)
    expected = width * height * 5 // 4
    if buf.size != expected:
        raise ValueError(f"{bin_path}: got {buf.size} bytes, expected {expected}")

    p = buf.reshape(-1, 5).astype(np.uint16)
    b0, b1, b2, b3, b4 = p[:, 0], p[:, 1], p[:, 2], p[:, 3], p[:, 4]

    raw = np.empty(width * height, dtype=np.uint16)
    raw[0::4] = (b0 << 2) | (b4 & 0x03)
    raw[1::4] = (b1 << 2) | ((b4 >> 2) & 0x03)
    raw[2::4] = (b2 << 2) | ((b4 >> 4) & 0x03)
    raw[3::4] = (b3 << 2) | ((b4 >> 6) & 0x03)
    return raw.reshape(height, width)


def pack_rggb(raw: np.ndarray) -> np.ndarray:
    """按 RGGB pattern 打包成 [4, H/2, W/2],与训练数据格式一致。"""
    height, width = raw.shape
    if height % 2:
        raw = raw[:-1, :]
    if width % 2:
        raw = raw[:, :-1]
    return np.stack(
        [
            raw[0::2, 0::2],  # R
            raw[0::2, 1::2],  # G1
            raw[1::2, 1::2],  # B
            raw[1::2, 0::2],  # G2
        ],
        axis=0,
    ).astype(np.float32)


def parse_clean_name(path: Path) -> dict:
    """解析 clean_{pair}_exp[_]?{exp}_gain{gain}.bin。"""
    match = re.match(
        r"clean_(?P<pair>\d+)_exp_?(?P<exp>\d+)_gain(?P<gain>\d+)\.bin$",
        path.name,
    )
    if not match:
        raise ValueError(f"Unexpected clean bin filename: {path.name}")
    out = match.groupdict()
    out["pair"] = int(out["pair"])
    out["exp"] = int(out["exp"])
    out["gain"] = int(out["gain"])
    return out


def positions(length: int, crop: int, step: int, thresh: int) -> list[int]:
    """生成滑窗起始位置,末尾若剩余 > thresh 则补一个对齐到末端的位置。"""
    if length < crop:
        return []
    out = list(np.arange(0, length - crop + 1, step))
    if length - (out[-1] + crop) > thresh:
        out.append(length - crop)
    return out


def augment_packed(im: np.ndarray, aug_id: int) -> np.ndarray:
    """对 packed 后的 [4, H, W] 应用安全的 Bayer 几何增强。

    aug_id:
      0 -> 原样
      1 -> 水平翻转 (左右)
      2 -> 垂直翻转 (上下)
      3 -> 180° 旋转 (= H + V)
    """
    if aug_id == 0:
        return im
    if aug_id == 1:
        return im[:, :, ::-1]
    if aug_id == 2:
        return im[:, ::-1, :]
    if aug_id == 3:
        return im[:, ::-1, ::-1]
    raise ValueError(f"Unsupported aug_id: {aug_id}")


def process_bin(
    src: Path,
    out_root: Path,
    width: int,
    height: int,
    black_level: int,
    white_level: int,
    crop_h: int,
    crop_w: int,
    step_h: int,
    step_w: int,
    thresh_h: int,
    thresh_w: int,
    aug_ids: list[int],
) -> int:
    """读取一个 clean bin,切 patch + 增强,落盘为 npz。返回生成的样本数。"""
    meta = parse_clean_name(src)
    raw = unpack_raw10_mipi(src, width, height)
    im = pack_rggb(raw)  # [4, H/2, W/2]

    bl = np.full((4, 1, 1), float(black_level), dtype=np.float32)
    wl = np.full((4, 1, 1), float(white_level), dtype=np.float32)
    wb = np.ones(4, dtype=np.float32)

    _, hp, wp = im.shape
    # crop_h / crop_w 是 packed 后的尺寸(已经除以 2)
    h_space = positions(hp, crop_h, step_h, thresh_h)
    w_space = positions(wp, crop_w, step_w, thresh_w)
    if not h_space or not w_space:
        raise ValueError(
            f"{src.name}: packed {hp}x{wp} 小于 crop {crop_h}x{crop_w}, 无法切片"
        )

    out_root.mkdir(parents=True, exist_ok=True)
    pair_id = meta["pair"]
    gain = meta["gain"]

    count = 0
    for h in h_space:
        for w in w_space:
            patch = np.ascontiguousarray(im[:, h:h + crop_h, w:w + crop_w])
            for aug_id in aug_ids:
                aug = np.ascontiguousarray(augment_packed(patch, aug_id))
                fname = (
                    f"pair{pair_id:02d}_gain{gain:04d}"
                    f"_h{h:04d}w{w:04d}_a{aug_id}.npz"
                )
                np.savez(
                    out_root / fname,
                    im=aug,
                    wb=wb,
                    ccm=DEFAULT_CCM,
                    black_level=bl,
                    white_level=wl,
                    raw_pattern=RAW_PATTERN_RGGB,
                    source=str(src),
                    aug_id=aug_id,
                )
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "将 pairs-12 中的 clean RAW10 bin 解包并离线增强为 RAWGTDataset 兼容的 npz, "
            "用于在虚拟相机噪声基础上做小数据再训练"
        )
    )
    parser.add_argument(
        "--src-root",
        default="/home/shared_files/datasets/led/fintune-dataset/pairs-12",
        help="包含 pair_*_exp*x_gain*x/clean_*.bin 的根目录",
    )
    parser.add_argument(
        "--out-root",
        default=(
            "/home/lizhengwu/desktop/LED/datasets/ICCV23-LED/"
            "pairs12_gt_retrain_patches_480x640_sensor10"
        ),
        help="增强后 npz 输出根目录(扁平结构,可直接被 RAWGTDataset 加载)",
    )
    parser.add_argument("--width", type=int, default=1280, help="RAW 原图宽度")
    parser.add_argument("--height", type=int, default=720, help="RAW 原图高度")
    parser.add_argument("--black-level", type=int, default=65)
    parser.add_argument("--white-level", type=int, default=1023)
    # 注意: crop_h / crop_w 是 packed 后的尺寸(已经除以 2)
    # 原始 1280x720 -> packed 360x640
    # 想要原图等效 480x640 -> packed 240x320
    parser.add_argument("--crop-h-packed", type=int, default=240,
                        help="packed 域裁剪高度(对应原图 2x)")
    parser.add_argument("--crop-w-packed", type=int, default=320,
                        help="packed 域裁剪宽度(对应原图 2x)")
    parser.add_argument("--step-h-packed", type=int, default=120)
    parser.add_argument("--step-w-packed", type=int, default=160)
    parser.add_argument("--thresh-h-packed", type=int, default=60)
    parser.add_argument("--thresh-w-packed", type=int, default=80)
    parser.add_argument(
        "--aug-ids",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3],
        help="使用的增强 id 列表 (0=原, 1=H, 2=V, 3=180°)",
    )
    args = parser.parse_args()

    src_root = Path(args.src_root)
    out_root = Path(args.out_root)
    if not src_root.exists():
        raise FileNotFoundError(f"src-root 不存在: {src_root}")

    # 收集所有 clean bin
    clean_paths: list[Path] = []
    for folder in sorted(p for p in src_root.iterdir() if p.is_dir()):
        for bin_path in sorted(folder.glob("clean_*.bin")):
            clean_paths.append(bin_path)

    if not clean_paths:
        raise RuntimeError(f"在 {src_root} 下没找到任何 clean_*.bin")

    print(f"=== 找到 {len(clean_paths)} 个 clean bin: ===")
    for p in clean_paths:
        print(f"  {p}")
    print(f"=== 输出目录: {out_root} ===")
    print(
        f"=== packed crop: {args.crop_h_packed}x{args.crop_w_packed}, "
        f"step: {args.step_h_packed}x{args.step_w_packed}, "
        f"augs: {args.aug_ids} ==="
    )

    total = 0
    for src in clean_paths:
        n = process_bin(
            src=src,
            out_root=out_root,
            width=args.width,
            height=args.height,
            black_level=args.black_level,
            white_level=args.white_level,
            crop_h=args.crop_h_packed,
            crop_w=args.crop_w_packed,
            step_h=args.step_h_packed,
            step_w=args.step_w_packed,
            thresh_h=args.thresh_h_packed,
            thresh_w=args.thresh_w_packed,
            aug_ids=args.aug_ids,
        )
        print(f"  {src.name} -> {n} patches")
        total += n

    print(f"=== 共生成 {total} 个训练 patch ===")


if __name__ == "__main__":
    main()
