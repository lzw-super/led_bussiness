import argparse
import os
from glob import glob
from multiprocessing import Pool
from os import path as osp

import numpy as np
import rawpy
from tqdm import tqdm


def pack_raw_bayer(raw: np.ndarray, raw_pattern: np.ndarray):
    if raw_pattern.size > 4 or raw_pattern.max() > 3:
        return None

    r = np.where(raw_pattern == 0)
    g1 = np.where(raw_pattern == 1)
    b = np.where(raw_pattern == 2)
    g2 = np.where(raw_pattern == 3)

    height, width = raw.shape
    if height % 2:
        height -= 1
    if width % 2:
        width -= 1

    return np.stack(
        (
            raw[r[0][0]:height:2, r[1][0]:width:2],
            raw[g1[0][0]:height:2, g1[1][0]:width:2],
            raw[b[0][0]:height:2, b[1][0]:width:2],
            raw[g2[0][0]:height:2, g2[1][0]:width:2],
        ),
        axis=0,
    ).astype(np.float32)


def readimg(path):
    raw = rawpy.imread(path)
    if raw.raw_type == rawpy.RawType.Stack:
        raw.close()
        return None, None

    raw_vis = raw.raw_image_visible.copy()
    raw_pattern = raw.raw_pattern
    wb = np.array(raw.camera_whitebalance, dtype=np.float32).copy()
    wb /= wb[1]
    ccm = np.array(raw.rgb_camera_matrix[:3, :3], dtype=np.float32).copy()
    black_level = np.array(raw.black_level_per_channel, dtype=np.float32).reshape(4, 1, 1)
    if raw.camera_white_level_per_channel is not None:
        white_level = np.array(raw.camera_white_level_per_channel, dtype=np.float32)
    else:
        white_level = np.array(raw.white_level, dtype=np.float32)
    if white_level.size == 1:
        white_level = white_level.repeat(4)
    white_level = white_level.reshape(4, 1, 1)
    raw.close()

    return pack_raw_bayer(raw_vis, raw_pattern), wb, ccm, black_level, white_level


def remap_levels(img, black_level, white_level, target_black, target_white):
    img = (img - black_level) / (white_level - black_level)
    img = np.clip(img, 0.0, 1.0)
    target_black = np.full((4, 1, 1), target_black, dtype=np.float32)
    target_white = np.full((4, 1, 1), target_white, dtype=np.float32)
    img = np.round(img * (target_white - target_black) + target_black).astype(np.float32)
    return img, target_black, target_white


def positions(length, crop, step, thresh):
    if length < crop:
        return []
    out = list(np.arange(0, length - crop + 1, step))
    if length - (out[-1] + crop) > thresh:
        out.append(length - crop)
    return out


def worker(path, opt):
    img_name, extension = osp.splitext(osp.basename(path))
    img, wb, ccm, black_level, white_level = readimg(path)
    if img is None:
        return f"Processing {img_name} failed"

    if opt["remap_to_target_levels"]:
        img, black_level, white_level = remap_levels(
            img,
            black_level,
            white_level,
            opt["target_black_level"],
            opt["target_white_level"],
        )

    _, height, width = img.shape
    h_space = positions(height, opt["crop_height"], opt["step_height"], opt["thresh_height"])
    w_space = positions(width, opt["crop_width"], opt["step_width"], opt["thresh_width"])
    if not h_space or not w_space:
        return f"Processing {img_name} skipped: image {height}x{width} smaller than crop"

    index = 0
    for h in h_space:
        for w in w_space:
            index += 1
            cropped_img = np.ascontiguousarray(
                img[:, h:h + opt["crop_height"], w:w + opt["crop_width"]]
            )
            np.savez(
                osp.join(opt["save_folder"], f"{img_name}_s{index:03d}{extension}"),
                im=cropped_img,
                wb=wb,
                ccm=ccm,
                black_level=black_level,
                white_level=white_level,
            )
    return f"Processing {img_name}"


def extract_subimages(opt):
    os.makedirs(opt["save_folder"], exist_ok=True)
    img_list = list(sorted(glob(f'{opt["input_folder"]}/*{opt["suffix"]}')))
    pbar = tqdm(total=len(img_list), unit="image", desc="Extract")
    pool = Pool(opt["n_thread"])
    for path in img_list:
        pool.apply_async(worker, args=(path, opt), callback=lambda _: pbar.update(1))
    pool.close()
    pool.join()
    pbar.close()
    print("All processes done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--save-path", type=str, required=True)
    parser.add_argument("--suffix", type=str, default=".ARW")
    parser.add_argument("--n-thread", default=8, type=int)
    parser.add_argument("--crop-height", default=480, type=int)
    parser.add_argument("--crop-width", default=640, type=int)
    parser.add_argument("--step-height", default=360, type=int)
    parser.add_argument("--step-width", default=480, type=int)
    parser.add_argument("--thresh-height", default=120, type=int)
    parser.add_argument("--thresh-width", default=160, type=int)
    parser.add_argument("--remap-to-target-levels", action="store_true")
    parser.add_argument("--target-black-level", default=65, type=int)
    parser.add_argument("--target-white-level", default=1023, type=int)
    args = parser.parse_args()

    suffix = args.suffix if args.suffix.startswith(".") else "." + args.suffix
    extract_subimages(
        {
            "input_folder": args.data_path,
            "save_folder": args.save_path,
            "suffix": suffix,
            "n_thread": args.n_thread,
            "crop_height": args.crop_height,
            "crop_width": args.crop_width,
            "step_height": args.step_height,
            "step_width": args.step_width,
            "thresh_height": args.thresh_height,
            "thresh_width": args.thresh_width,
            "remap_to_target_levels": args.remap_to_target_levels,
            "target_black_level": args.target_black_level,
            "target_white_level": args.target_white_level,
        }
    )


if __name__ == "__main__":
    main()
