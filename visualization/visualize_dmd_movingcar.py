"""
Visualization script for DMD (Dynamic Mode Decomposition) on Moving Car dataset.
Uses PyDMD's DMDBase/DMD for data-driven spatiotemporal prediction.

Usage: python visualize_dmd_movingcar.py --idx 1 --data_root ./data
No checkpoint needed — DMD is fit directly on the input frames at inference time.
"""
import os
import sys
import argparse
import numpy as np

# Add parent directory to path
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

def show_video_gif_multiple(input_frames, true_frames, pred_frames,
                             use_rgb=False, out_path='output.gif', fps=4):
    from PIL import Image, ImageDraw, ImageFont

    duration_ms = int(1000 / fps)
    LABEL_H = 14
    FRAME_H = 12
    GAP = 2

    def to_pil_gray(frame):
        gray = np.clip(frame, 0.0, 1.0).mean(axis=0)
        return Image.fromarray((gray * 255).astype(np.uint8), mode='L')

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
    except Exception:
        font = ImageFont.load_default()
        font_small = font

    def make_frame(left, right, frame_idx, total, gap=GAP):
        W = left.width * 2 + gap
        H = LABEL_H + FRAME_H + left.height
        canvas = Image.new('L', (W, H), color=0)
        draw = ImageDraw.Draw(canvas)

        # 第一行：标签
        for label, x_start in [("Ground Truth", 0), ("Prediction", left.width + gap)]:
            bbox = draw.textbbox((0, 0), label, font=font)
            text_w = bbox[2] - bbox[0]
            x = x_start + (left.width - text_w) // 2
            draw.text((x, 1), label, fill=255, font=font)

        # 第二行：帧编号
        frame_label = f"Frame {frame_idx}/{total}"
        bbox = draw.textbbox((0, 0), frame_label, font=font_small)
        text_w = bbox[2] - bbox[0]
        draw.text(((W - text_w) // 2, LABEL_H + 1), frame_label, fill=180, font=font_small)

        # 图像
        canvas.paste(left,  (0,               LABEL_H + FRAME_H))
        canvas.paste(right, (left.width + gap, LABEL_H + FRAME_H))
        return canvas

    T_in  = len(input_frames)
    T_out = len(true_frames)
    total = T_in + T_out
    gif_frames = []

    for i, frame in enumerate(input_frames):
        img = to_pil_gray(frame)
        gif_frames.append(make_frame(img, img, i + 1, total))

    for i, (true_f, pred_f) in enumerate(zip(true_frames, pred_frames)):
        gif_frames.append(make_frame(to_pil_gray(true_f), to_pil_gray(pred_f), T_in + i + 1, total))

    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0
    )
    print(f"GIF saved → {out_path}  ({len(gif_frames)} frames @ {fps} fps)")

try:
    from pydmd import DMD
except ImportError:
    raise ImportError("PyDMD not found. Install with: pip install pydmd")


def dmd_predict(input_frames, n_frames_output=10, svd_rank=10):
    """
    Fit DMD on input frames and forecast n_frames_output future frames.

    Args:
        input_frames: numpy array of shape (T, C, H, W), values in [0, 1]
        n_frames_output: number of future frames to predict
        svd_rank: DMD truncation rank (0 = auto optimal rank)

    Returns:
        pred_frames: numpy array of shape (n_frames_output, C, H, W)
    """
    T, C, H, W = input_frames.shape
    pred_channels = []

    for c in range(C):
        # Flatten spatial dims: shape (H*W, T)
        data = input_frames[:, c, :, :].reshape(T, H * W).T  # (H*W, T)

        dmd = DMD(svd_rank=svd_rank, exact=True)
        dmd.fit(data)

        # Extend time window to include future frames
        dmd.dmd_time['tend'] = dmd.original_time['tend'] + n_frames_output

        # Take only the forecasted portion and use real part
        future = np.real(dmd.reconstructed_data[:, T:])  # (H*W, n_frames_output)
        future = np.clip(future, 0.0, 1.0)

        # Reshape back to (n_frames_output, H, W)
        pred_channels.append(future.T.reshape(n_frames_output, H, W))

    # Stack channels: (n_frames_output, C, H, W)
    return np.stack(pred_channels, axis=1)


def visualize_prediction(input_frames, pred_frames, true_frames, output_dir, idx):
    """Visualize input, prediction and ground truth"""

    os.makedirs(output_dir, exist_ok=True)

    print("Saving individual output frames (11-20)...")
    frame_dir = os.path.join(output_dir, f'idx{idx}')
    os.makedirs(frame_dir, exist_ok=True)
    for i, frame in enumerate(pred_frames):
        save_gray_frame(frame, os.path.join(frame_dir, f'{11 + i}.png'))

    print("Generating GIF...")
    show_video_gif_multiple(
        input_frames,
        true_frames,
        pred_frames,
        use_rgb=False,
        out_path=os.path.join(output_dir, f'comparison_idx{idx}.gif')
    )

    print(f"\nVisualization saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Visualize DMD predictions on Moving Car dataset')
    parser.add_argument('--data_root', type=str, default='./data', help='Root directory of dataset')
    parser.add_argument('--idx', type=int, default=1, help='Index of sample to visualize')
    parser.add_argument('--n_frames_input', type=int, default=10, help='Number of input frames')
    parser.add_argument('--n_frames_output', type=int, default=10, help='Number of output frames to predict')
    parser.add_argument('--image_size', type=int, default=256, help='Image size')
    parser.add_argument('--svd_rank', type=int, default=10, help='DMD SVD rank (0 = auto)')
    parser.add_argument('--output_dir', type=str, default='./visualization/outputs/dmd', help='Output directory')

    args = parser.parse_args()

    print(f"Fitting DMD on sample idx={args.idx} (no checkpoint needed)")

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
    input_np = input_frames.numpy()   # (T, C, H, W)
    true_np = true_frames.numpy()

    print(f"Running DMD (svd_rank={args.svd_rank})...")
    pred_np = dmd_predict(input_np, n_frames_output=args.n_frames_output, svd_rank=args.svd_rank)

    visualize_prediction(input_np, pred_np, true_np, args.output_dir, args.idx)

    print("\nDone!")


if __name__ == '__main__':
    main()
