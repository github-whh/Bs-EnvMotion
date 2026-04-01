"""
Visualization script for VMRNN-B on Moving Car dataset
Usage: python visualize_vmrnn_movingcar.py --idx 0 --checkpoint path/to/checkpoint.pth
"""
import os
import sys
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openstl.datasets.dataloader_moving_car import MovingCar
from openstl.api import BaseExperiment
from openstl.utils import create_parser, default_parser, load_config, update_config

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

def load_model_and_predict(checkpoint_path, data_root, idx, n_frames_input=10, n_frames_output=10, image_size=256, device='cuda'):
    """Load trained model and make prediction on specified sample"""

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Setup config following the same pattern as tools/train.py
    args = create_parser().parse_args(['--method', 'vmrnn_b', '--no_display_method_info'])
    config = args.__dict__

    # Load method-specific config file
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'configs', 'movingcar', 'vmrnn_b.py')
    loaded_cfg = load_config(cfg_path)
    config = update_config(config, loaded_cfg, exclude_keys=['method'])

    # Fill in None values with defaults
    default_values = default_parser()
    for attribute in default_values.keys():
        if config[attribute] is None:
            config[attribute] = default_values[attribute]

    # Ensure in_shape is set correctly for model initialization
    config['in_shape'] = [n_frames_input, 1, image_size, image_size]
    config['device'] = device
    # Update args namespace with merged config
    for key, value in config.items():
        setattr(args, key, value)

    # Create test dataset
    test_set = MovingCar(
        root=os.path.join(data_root, 'movingcar'),
        is_train=False,
        n_frames_input=n_frames_input,
        n_frames_output=n_frames_output,
        image_size=image_size,
        use_augment=False,
        train_ratio=0.8
    )

    # Get specific sample
    input_frames, output_frames = test_set[idx]

    # Add batch dimension: dataset returns (T, C, H, W) -> (B, T, C, H, W)
    # VMRNN_B.forward(batch_x, batch_y) handles BHWC conversion internally
    input_frames = input_frames.unsqueeze(0).to(device)
    output_frames = output_frames.unsqueeze(0).to(device)

    # Load model
    exp = BaseExperiment(args, strategy='auto')
    exp.method.load_state_dict(checkpoint['state_dict'])
    exp.method.to(device)
    exp.method.eval()

    # Make prediction via VMRNN_B.forward (handles concat + BHWC permute internally)
    with torch.no_grad():
        pred_frames = exp.method(input_frames, output_frames)

    # Convert to numpy: all are (B, T, C, H, W)
    input_np = input_frames.cpu().numpy()[0]
    pred_np = pred_frames.cpu().numpy()[0]
    true_np = output_frames.cpu().numpy()[0]

    return input_np, pred_np, true_np


def visualize_prediction(input_frames, pred_frames, true_frames, output_dir, idx):
    """Visualize input, prediction and ground truth"""

    os.makedirs(output_dir, exist_ok=True)

    # Save individual predicted output frames (numbered 11-20)
    print(f"Saving individual output frames (11-20)...")
    frame_dir = os.path.join(output_dir, f'idx{idx}')
    os.makedirs(frame_dir, exist_ok=True)
    for i, frame in enumerate(pred_frames):
        save_gray_frame(frame, os.path.join(frame_dir, f'{11 + i}.png'))

    # Generate GIF
    print(f"Generating GIF...")
    show_video_gif_multiple(
        input_frames,
        true_frames,
        pred_frames,
        use_rgb=False,
        out_path=os.path.join(output_dir, f'comparison_idx{idx}.gif')
    )

    print(f"\nVisualization saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Visualize VMRNN-B predictions on Moving Car dataset')
    parser.add_argument('--checkpoint', type=str, default='/home/haohan/OpenSTL/OpenSTL/work_dirs/Car_VMLSTM/checkpoints/best.ckpt', help='Path to model checkpoint')
    parser.add_argument('--data_root', type=str, default='./data', help='Root directory of dataset')
    parser.add_argument('--idx', type=int, default=1, help='Index of sample to visualize')
    parser.add_argument('--n_frames_input', type=int, default=10, help='Number of input frames')
    parser.add_argument('--n_frames_output', type=int, default=10, help='Number of output frames')
    parser.add_argument('--image_size', type=int, default=256, help='Image size (width/height)')
    parser.add_argument('--output_dir', type=str, default='./visualization/outputs/vmlstm', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use (cuda/cpu)')

    args = parser.parse_args()

    print(f"Loading model from {args.checkpoint}")
    print(f"Visualizing sample idx={args.idx}")

    # Load model and predict
    input_frames, pred_frames, true_frames = load_model_and_predict(
        args.checkpoint,
        args.data_root,
        args.idx,
        args.n_frames_input,
        args.n_frames_output,
        args.image_size,
        args.device
    )

    # Visualize
    visualize_prediction(
        input_frames,
        pred_frames,
        true_frames,
        args.output_dir,
        args.idx
    )

    print("\nDone!")


if __name__ == '__main__':
    main()
