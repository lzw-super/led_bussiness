#!/usr/bin/env python3
"""Prepare packed MIPI RAW10 pairs for LED fine-tuning.

The LED paired RAW loader expects npz files with 4-channel packed Bayer data and
a pair-list whose filenames contain shutter strings such as ``_0.034s.``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np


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


def parse_bin_name(path: Path) -> dict[str, int | str]:
    match = re.match(
        r"(?P<kind>noisy|clean)_(?P<pair>\d+)_exp_?(?P<exp>\d+)_gain(?P<gain>\d+)\.bin$",
        path.name,
    )
    if not match:
        raise ValueError(f"Unexpected bin filename: {path.name}")
    out: dict[str, int | str] = match.groupdict()
    out["pair"] = int(out["pair"])
    out["exp"] = int(out["exp"])
    out["gain"] = int(out["gain"])
    return out


def format_seconds(exp_us: int) -> str:
    seconds = exp_us / 1_000_000
    return f"{seconds:.6f}".rstrip("0").rstrip(".")


def save_npz(
    src: Path,
    dst: Path,
    width: int,
    height: int,
    black_level: int,
    white_level: int,
) -> None:
    raw = unpack_raw10_mipi(src, width, height)
    im = pack_rggb(raw)
    black = np.full((4, 1, 1), black_level, dtype=np.float32)
    white = np.full((4, 1, 1), white_level, dtype=np.float32)
    wb = np.ones(4, dtype=np.float32)

    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dst,
        im=im,
        black_level=black,
        white_level=white,
        wb=wb,
        ccm=DEFAULT_CCM,
        raw_pattern=RAW_PATTERN_RGGB,
        source=str(src),
    )


def build_dataset(args: argparse.Namespace) -> list[str]:
    src_root = Path(args.src_root)
    out_root = Path(args.out_root)
    pair_lines: list[str] = []

    for folder in sorted(p for p in src_root.iterdir() if p.is_dir()):
        folder_match = re.match(r"pair_(\d+)_exp(\d+)x_gain(\d+)x$", folder.name)
        if folder_match is None:
            continue

        # 从文件夹名称获取 gain_x 作为比值（ratio），替代原来的 exp_x
        folder_gain_x = int(folder_match.group(3))  # gain8x -> 8, gain16x -> 16, gain32x -> 32

        by_gain: dict[int, dict[str, Path]] = {}
        meta_by_path: dict[Path, dict[str, int | str]] = {}
        for bin_path in sorted(folder.glob("*.bin")):
            meta = parse_bin_name(bin_path)
            meta_by_path[bin_path] = meta
            by_gain.setdefault(int(meta["gain"]), {})[str(meta["kind"])] = bin_path

        for gain, paths in sorted(by_gain.items()):
            if "noisy" not in paths or "clean" not in paths:
                raise ValueError(f"{folder}: gain {gain} does not have both noisy and clean files")

            rel_entries = {}
            for kind in ("noisy", "clean"):
                src = paths[kind]
                meta = meta_by_path[src]
                # 使用文件夹 gain_x 作为比值
                # noisy 使用 "_1s"（基准），clean 使用 "_{gain_x}s"
                # 这样 ratio = shutter_gt / shutter_lq = folder_gain_x
                if kind == "noisy":
                    seconds_str = "1s"  # 基准曝光时间
                else:  # clean
                    seconds_str = f"{folder_gain_x}s"  # 比值 = 8, 16, 32
                stem = f"{kind}_{meta['pair']:02d}_gain{gain}_{seconds_str}.RAW10"
                rel_no_postfix = Path(folder.name) / stem
                dst = out_root / f"{rel_no_postfix}.npz"
                save_npz(src, dst, args.width, args.height, args.black_level, args.white_level)
                rel_entries[kind] = rel_no_postfix.as_posix()

            pair_lines.append(f"{rel_entries['noisy']} {rel_entries['clean']}")

    pair_list = out_root / "pair_list.txt"
    pair_list.parent.mkdir(parents=True, exist_ok=True)
    pair_list.write_text("\n".join(pair_lines) + "\n", encoding="utf-8")
    return pair_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RAW10 pairs-12 data for LED fine-tuning")
    parser.add_argument(
        "--src-root",
        default="/home/shared_files/datasets/led/fintune-dataset/pairs-12",
        help="Folder with pair_*_exp*x_gain*x RAW10 bin subfolders",
    )
    parser.add_argument(
        "--out-root",
        default="/home/shared_files/datasets/led/fintune-dataset/pairs-12_npz",
        help="Output root for LED npz files and pair_list.txt",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--black-level", type=int, default=65)
    parser.add_argument("--white-level", type=int, default=1023)
    args = parser.parse_args()

    pair_lines = build_dataset(args)
    print(f"saved {len(pair_lines)} pairs to {Path(args.out_root) / 'pair_list.txt'}")
    for line in pair_lines:
        print(line)


if __name__ == "__main__":
    main()
