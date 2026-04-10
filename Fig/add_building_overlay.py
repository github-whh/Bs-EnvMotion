"""
读取 building.png（灰度图），将像素值为1的位置作为建筑索引，
再读取 11.png ~ 20.png（灰度图），先用 viridis 渲染，再给建筑叠加柔和蓝色，
结果保存为 11_blue.png ~ 20_blue.png。

Usage:
    python Fig/add_building_overlay.py
    python Fig/add_building_overlay.py --fig_dir ./Fig --out_dir ./Fig/output
"""
import os
import argparse
import numpy as np
from PIL import Image
import matplotlib.cm as cm


def apply_viridis(gray):
    """将归一化灰度图 (0~255 或 0~1) 映射为 RGB viridis 图像，返回 uint8 HxWx3"""
    # 确保输入在 [0,1]
    if gray.max() > 1:
        gray = gray.astype(np.float32) / 255.0
    else:
        gray = gray.astype(np.float32)
    gray = np.clip(gray, 0, 1)

    # matplotlib 的 viridis 返回 RGBA 浮点数组 [0,1]
    rgba = cm.viridis(gray)  # shape: HxWx4
    rgb = (rgba[..., :3] * 255 + 0.5).astype(np.uint8)  # 转 uint8
    return rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fig_dir', type=str,
                        default='visualization/outputs/special/paper/DMD',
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

    # 柔和蓝色 (R, G, B) — 不刺眼的天蓝色
    overlay_b = np.array([70, 170, 240], dtype=np.uint8)

    print(f"Building mask shape: {building.shape}, building pixels: {mask.sum()}")

    for idx in range(11, 21):
        img_path = os.path.join(args.fig_dir, f'{idx}.png')
        if not os.path.exists(img_path):
            print(f"  [skip] {img_path} not found")
            continue

        gray = np.array(Image.open(img_path).convert('L'))  # (H, W)

        # viridis 渲染
        rgb = apply_viridis(gray)

        # 建筑位置叠加柔和蓝色
        rgb[mask] = overlay_b

        out_path = os.path.join(out_dir, f'{idx}_blue.png')
        Image.fromarray(rgb, mode='RGB').save(out_path)
        print(f"  Saved {out_path}")

    print("Done.")


if __name__ == '__main__':
    main()
