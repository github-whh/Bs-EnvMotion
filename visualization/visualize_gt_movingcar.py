"""
Visualization script for Ground Truth on Moving Car dataset.
Outputs input frames, ground truth frames, and individual idx*_output11~20.png.

Usage: python visualization/visualize_gt_movingcar.py --idx 1 --data_root ./data
"""
import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openstl.datasets.dataloader_moving_car import MovingCar
from openstl.utils import show_video_gif_multiple

from PIL import Image
def save_gray_frame(arr, out_path):
    """Save a single grayscale frame (H,W) or (1,H,W) as PNG."""
    if arr.ndim == 3:
        arr = arr[0]
    img = Image.fromarray((arr * 255).clip(0, 255).astype(np.uint8), mode='L')
    img.save(out_path)


def main():
    parser = argparse.ArgumentParser(description='Visualize Ground Truth on Moving Car dataset')
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--idx', type=int, default=136)
    parser.add_argument('--n_frames_input', type=int, default=10)
    parser.add_argument('--n_frames_output', type=int, default=10)
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--output_dir', type=str, default='./visualization/outputs/gt')
    args = parser.parse_args()

    test_set = MovingCar(
        root=os.path.join(args.data_root, 'movingcar'),
        is_train=False,
        n_frames_input=args.n_frames_input,
        n_frames_output=args.n_frames_output,
        image_size=args.image_size,
        use_augment=False,
        train_ratio=0.8
    )

    input_frames, true_frames = test_set[args.idx]
    input_np = input_frames.numpy()
    true_np = true_frames.numpy()

    os.makedirs(args.output_dir, exist_ok=True)
    idx = args.idx

    print("Saving individual ground truth frames (11-20)...")
    frame_dir = os.path.join(args.output_dir, f'idx{idx}')
    os.makedirs(frame_dir, exist_ok=True)
    for i, frame in enumerate(true_np):
        save_gray_frame(frame, os.path.join(frame_dir, f'{11 + i}.png'))

    print(f"\nGround truth saved to {args.output_dir}")
    print("Done!")


if __name__ == '__main__':
    main()
