"""
读取 building.png（灰度图），将像素值为1的位置作为建筑索引，
再读取 11.png ~ 20.png（灰度图），将这些图片转为 RGB，
并把建筑索引对应位置染为纯蓝色 (0, 0, 255)，
结果保存为 11_blue.png ~ 20_blue.png。

Usage:
    python Fig/add_building_overlay.py
    python Fig/add_building_overlay.py --fig_dir ./Fig --out_dir ./Fig/output
"""
import os
import argparse
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fig_dir', type=str, default='/home/haohan/OpenSTL/OpenSTL/visualization/outputs/gt',
                        help='Directory containing building.png and 11~20.png')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output directory (default: same as fig_dir)')
    args = parser.parse_args()

    out_dir = args.out_dir or args.fig_dir
    os.makedirs(out_dir, exist_ok=True)

    # 读取 building mask
    building_path = os.path.join(args.fig_dir, 'building.png')
    building = np.array(Image.open(building_path).convert('L'))
    mask = (building > 0)  # True 表示有建筑

    print(f"Building mask shape: {building.shape}, building pixels: {mask.sum()}")

    for idx in range(11, 21):
        img_path = os.path.join(args.fig_dir, f'idx1_output{idx}.png')
        if not os.path.exists(img_path):
            print(f"  [skip] {img_path} not found")
            continue

        gray = np.array(Image.open(img_path).convert('L'))  # (H, W)

        # 灰度图转 RGB
        rgb = np.stack([gray, gray, gray], axis=-1)  # (H, W, 3)

        # 建筑位置染为纯蓝色
        rgb[mask, 0] = 0    # R
        rgb[mask, 1] = 0    # G
        rgb[mask, 2] = 255  # B

        out_path = os.path.join(out_dir, f'{idx}_blue.png')
        Image.fromarray(rgb.astype(np.uint8), mode='RGB').save(out_path)
        print(f"  Saved {out_path}")

    print("Done.")


if __name__ == '__main__':
    main()
