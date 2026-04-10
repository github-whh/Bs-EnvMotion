"""
Consolidated visualization script for Moving Car dataset.
Generates a single GIF with columns: GT | DMD | ConvLSTM | PhyDNet | SimVP | VMLSTM

Usage: python visualize_all_methods_movingcar.py --idx 1 --data_root ./data
"""
import os
import sys
import glob
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openstl.datasets.dataloader_moving_car import MovingCar
from openstl.api import BaseExperiment
from openstl.utils import create_parser, default_parser, load_config, update_config

from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Helper: save single grayscale frame
# ---------------------------------------------------------------------------
def save_gray_frame(arr, out_path):
    if arr.ndim == 3:
        arr = arr[0]
    img = Image.fromarray((arr * 255).clip(0, 255).astype(np.uint8), mode='L')
    img.save(out_path)


# ---------------------------------------------------------------------------
# GIF generation: all methods side by side
# ---------------------------------------------------------------------------
def show_video_gif_all_methods(input_np, all_preds, gt_np,
                                method_names,
                                out_path='output.gif', fps=4):
    """
    Args:
        input_np:    (T_in, C, H, W) input frames
        all_preds:   list of (T_out, C, H, W) prediction arrays, one per method
                     (excluding GT, i.e. order matches method_names[1:])
        gt_np:       (T_out, C, H, W) ground truth frames
        method_names: list of method display names, e.g. ['GT','DMD','ConvLSTM',...]
        out_path:    output GIF path
        fps:         frames per second
    """
    duration_ms = int(1000 / fps)

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
        font_small = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
    except Exception:
        font = ImageFont.load_default()
        font_small = font

    def to_pil_gray(frame):
        gray = np.clip(frame, 0.0, 1.0).mean(axis=0)
        return Image.fromarray((gray * 255).astype(np.uint8), mode='L')

    T_in = len(input_np)
    T_out = len(all_preds[0])
    total = T_in + T_out
    n_methods = len(method_names)

    GIF_H_PADDING = 4
    GIF_W_PADDING = 4
    LABEL_H = 16
    FRAME_H = 14
    GAP = 3

    # Precompute canvas width from the first method's frame size
    sample_pil = to_pil_gray(input_np[0])
    frame_w = sample_pil.width
    frame_h = sample_pil.height

    canvas_w = frame_w * n_methods + GAP * (n_methods - 1) + GIF_W_PADDING * 2
    canvas_h = LABEL_H + FRAME_H + frame_h + GIF_H_PADDING * 2

    def make_frame(columns, frame_idx, total):
        """columns: list of PIL images, one per method."""
        canvas = Image.new('L', (canvas_w, canvas_h), color=0)
        draw = ImageDraw.Draw(canvas)

        # Top labels
        for col_idx, (name, img) in enumerate(zip(method_names, columns)):
            x_start = GIF_W_PADDING + col_idx * (frame_w + GAP)
            bbox = draw.textbbox((0, 0), name, font=font)
            text_w = bbox[2] - bbox[0]
            x = x_start + (frame_w - text_w) // 2
            draw.text((x, 2), name, fill=255, font=font)

        # Frame number (centered at bottom)
        frame_label = f"Frame {frame_idx}/{total}"
        bbox = draw.textbbox((0, 0), frame_label, font=font_small)
        text_w = bbox[2] - bbox[0]
        draw.text(((canvas_w - text_w) // 2, LABEL_H + 2),
                  frame_label, fill=180, font=font_small)

        # Paste frames
        for col_idx, img in enumerate(columns):
            x_start = GIF_W_PADDING + col_idx * (frame_w + GAP)
            y_start = LABEL_H + FRAME_H + GIF_H_PADDING
            canvas.paste(img, (x_start, y_start))

        return canvas

    gif_frames = []

    # --- Input frames (all columns show the same input) ---
    for i in range(T_in):
        img = to_pil_gray(input_np[i])
        columns = [img] * n_methods
        gif_frames.append(make_frame(columns, i + 1, total))

    # --- Output frames (GT column + each method's prediction) ---
    for i in range(T_out):
        columns = []
        for method_idx, method_name in enumerate(method_names):
            if method_idx == 0:
                # GT column
                columns.append(to_pil_gray(gt_np[i]))
            else:
                # method_idx 1 -> all_preds[0], method_idx 2 -> all_preds[1], ...
                columns.append(to_pil_gray(all_preds[method_idx - 1][i]))
        gif_frames.append(make_frame(columns, T_in + i + 1, total))

    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0
    )
    print(f"GIF saved -> {out_path}  ({len(gif_frames)} frames @ {fps} fps)")


# ---------------------------------------------------------------------------
# Per-method prediction functions
# ---------------------------------------------------------------------------
def load_dmd(data_root, idx, n_frames_input=10, n_frames_output=10, image_size=256):
    """DMD prediction (no checkpoint needed)."""
    try:
        from pydmd import DMD
    except ImportError:
        raise ImportError("PyDMD not found. Install with: pip install pydmd")

    test_set = MovingCar(
        root=os.path.join(data_root, 'movingcar'),
        is_train=False,
        n_frames_input=n_frames_input,
        n_frames_output=n_frames_output,
        image_size=image_size,
        use_augment=False,
        train_ratio=0.8
    )
    input_frames, true_frames = test_set[idx]
    input_np = input_frames.numpy()
    true_np = true_frames.numpy()

    # Run DMD per channel
    T, C, H, W = input_np.shape
    pred_channels = []
    for c in range(C):
        data = input_np[:, c, :, :].reshape(T, H * W).T
        dmd = DMD(svd_rank=10, exact=True)
        dmd.fit(data)
        dmd.dmd_time['tend'] = dmd.original_time['tend'] + n_frames_output
        future = np.real(dmd.reconstructed_data[:, T:])
        future = np.clip(future, 0.0, 1.0)
        pred_channels.append(future.T.reshape(n_frames_output, H, W))
    pred_np = np.stack(pred_channels, axis=1)
    return input_np, pred_np, true_np


def load_convlstm(checkpoint_path, data_root, idx,
                   n_frames_input=10, n_frames_output=10, device='cpu'):
    args = create_parser().parse_args(['--method', 'convlstm', '--no_display_method_info'])
    config = args.__dict__
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'configs', 'movingcar', 'ConvLSTM.py')
    loaded_cfg = load_config(cfg_path)
    config = update_config(config, loaded_cfg, exclude_keys=['method'])
    default_values = default_parser()
    for attribute in default_values.keys():
        if config[attribute] is None:
            config[attribute] = default_values[attribute]
    config['device'] = device
    for key, value in config.items():
        setattr(args, key, value)

    test_set = MovingCar(
        root=os.path.join(data_root, 'movingcar'),
        is_train=False,
        n_frames_input=n_frames_input,
        n_frames_output=n_frames_output,
        image_size=config.get('in_shape', [10, 1, 256, 256])[-1],
        use_augment=False,
        train_ratio=0.8
    )
    input_frames, output_frames = test_set[idx]
    input_frames = input_frames.unsqueeze(0).to(device)
    output_frames = output_frames.unsqueeze(0).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    exp = BaseExperiment(args, strategy='auto')
    exp.method.load_state_dict(checkpoint['state_dict'])
    exp.method.to(device)
    exp.method.eval()
    with torch.no_grad():
        pred_frames = exp.method(input_frames, torch.zeros_like(output_frames))

    return (input_frames.cpu().numpy()[0],
            pred_frames.cpu().numpy()[0],
            output_frames.cpu().numpy()[0])


def load_phydnet(checkpoint_path, data_root, idx,
                  n_frames_input=10, n_frames_output=10, device='cpu'):
    args = create_parser().parse_args(['--method', 'phydnet', '--no_display_method_info'])
    config = args.__dict__
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'configs', 'movingcar', 'PhyDNet.py')
    loaded_cfg = load_config(cfg_path)
    config = update_config(config, loaded_cfg, exclude_keys=['method'])
    default_values = default_parser()
    for attribute in default_values.keys():
        if config[attribute] is None:
            config[attribute] = default_values[attribute]
    config['device'] = device
    for key, value in config.items():
        setattr(args, key, value)

    test_set = MovingCar(
        root=os.path.join(data_root, 'movingcar'),
        is_train=False,
        n_frames_input=n_frames_input,
        n_frames_output=n_frames_output,
        image_size=config.get('in_shape', [10, 1, 256, 256])[-1],
        use_augment=False,
        train_ratio=0.8
    )
    input_frames, output_frames = test_set[idx]
    input_frames = input_frames.unsqueeze(0).to(device)
    output_frames = output_frames.unsqueeze(0).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    exp = BaseExperiment(args, strategy='auto')
    exp.method.load_state_dict(checkpoint['state_dict'])
    exp.method.to(device)
    exp.method.eval()
    with torch.no_grad():
        pred_frames = exp.method(input_frames, torch.zeros_like(output_frames))

    return (input_frames.cpu().numpy()[0],
            pred_frames.cpu().numpy()[0],
            output_frames.cpu().numpy()[0])


def load_simvp(checkpoint_path, data_root, idx,
                n_frames_input=10, n_frames_output=10, device='cpu'):
    args = create_parser().parse_args(['--method', 'simvp', '--no_display_method_info'])
    config = args.__dict__
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'configs', 'movingcar', 'SimVP.py')
    loaded_cfg = load_config(cfg_path)
    config = update_config(config, loaded_cfg, exclude_keys=['method'])
    default_values = default_parser()
    for attribute in default_values.keys():
        if config[attribute] is None:
            config[attribute] = default_values[attribute]
    config['device'] = device
    for key, value in config.items():
        setattr(args, key, value)

    test_set = MovingCar(
        root=os.path.join(data_root, 'movingcar'),
        is_train=False,
        n_frames_input=n_frames_input,
        n_frames_output=n_frames_output,
        image_size=config.get('in_shape', [10, 1, 256, 256])[-1],
        use_augment=False,
        train_ratio=0.8
    )
    input_frames, output_frames = test_set[idx]
    input_frames = input_frames.unsqueeze(0).to(device)
    output_frames = output_frames.unsqueeze(0).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    exp = BaseExperiment(args, strategy='auto')
    exp.method.load_state_dict(checkpoint['state_dict'])
    exp.method.to(device)
    exp.method.eval()
    with torch.no_grad():
        pred_frames = exp.method(input_frames)

    return (input_frames.cpu().numpy()[0],
            pred_frames.cpu().numpy()[0],
            output_frames.cpu().numpy()[0])


def load_vmlstm(checkpoint_path, data_root, idx,
                n_frames_input=10, n_frames_output=10,
                image_size=256, device='cuda'):
    args = create_parser().parse_args(['--method', 'vmlstm', '--no_display_method_info'])
    config = args.__dict__
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'configs', 'movingcar', 'vmlstm.py')
    loaded_cfg = load_config(cfg_path)
    config = update_config(config, loaded_cfg, exclude_keys=['method'])
    default_values = default_parser()
    for attribute in default_values.keys():
        if config[attribute] is None:
            config[attribute] = default_values[attribute]
    config['in_shape'] = [n_frames_input, 1, image_size, image_size]
    config['device'] = device
    for key, value in config.items():
        setattr(args, key, value)

    test_set = MovingCar(
        root=os.path.join(data_root, 'movingcar'),
        is_train=False,
        n_frames_input=n_frames_input,
        n_frames_output=n_frames_output,
        image_size=image_size,
        use_augment=False,
        train_ratio=0.8
    )
    input_frames, output_frames = test_set[idx]
    input_frames = input_frames.unsqueeze(0).to(device)
    output_frames = output_frames.unsqueeze(0).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    exp = BaseExperiment(args, strategy='auto')
    exp.method.load_state_dict(checkpoint['state_dict'])
    exp.method.to(device)
    exp.method.eval()
    with torch.no_grad():
        pred_frames = exp.method(input_frames, output_frames)

    return (input_frames.cpu().numpy()[0],
            pred_frames.cpu().numpy()[0],
            output_frames.cpu().numpy()[0])


# ---------------------------------------------------------------------------
# Resolve checkpoint paths via glob
# ---------------------------------------------------------------------------
def resolve_glob(path):
    """Return the first match for a glob pattern, or the path itself if no wildcard."""
    if '*' in path or '?' in path:
        matches = glob.glob(path)
        if matches:
            return matches[0]
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Visualize all Moving Car methods side-by-side')
    parser.add_argument('--idx', type=int, default=1,
                        help='Sample index')
    parser.add_argument('--data_root', type=str, default='./data',
                        help='Dataset root')
    parser.add_argument('--n_frames_input', type=int, default=10)
    parser.add_argument('--n_frames_output', type=int, default=10)
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--output_dir', type=str,
                        default='./visualization/outputs/all_methods')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--fps', type=int, default=4,
                        help='GIF frames per second')
    # Checkpoint paths
    parser.add_argument('--ckpt_convlstm',
                        default='./work_dirs/Car_ConvLSTM/checkpoints/best.ckpt')
    parser.add_argument('--ckpt_phydnet',
                        default='./work_dirs/Car_PhyDNet/checkpoints/best.ckpt')
    parser.add_argument('--ckpt_simvp',
                        default='./work_dirs/Car_SimVP/checkpoints/best.ckpt')
    parser.add_argument('--ckpt_vmlstm',
                        default='./work_dirs/Car_VMLSTM/checkpoints/best.ckpt')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    # Method names in display order
    method_names = ['GT', 'DMD', 'ConvLSTM', 'PhyDNet', 'SimVP', 'VMLSTM']

    # Load DMD (no checkpoint) to get GT + DMD predictions first
    print("Loading data and running DMD...")
    input_np, dmd_pred, true_np = load_dmd(
        args.data_root, args.idx,
        args.n_frames_input, args.n_frames_output, args.image_size)

    # Load each model
    # results layout: [DMD_pred, ConvLSTM_pred, PhyDNet_pred, SimVP_pred, VMLSTM_pred]
    results = [dmd_pred]

    # ConvLSTM
    print("Loading ConvLSTM...")
    ckpt_convlstm = resolve_glob(args.ckpt_convlstm)
    _, convlstm_pred, _ = load_convlstm(
        ckpt_convlstm, args.data_root, args.idx,
        args.n_frames_input, args.n_frames_output, device)
    results.append(convlstm_pred)

    # PhyDNet
    print("Loading PhyDNet...")
    ckpt_phydnet = resolve_glob(args.ckpt_phydnet)
    _, phydnet_pred, _ = load_phydnet(
        ckpt_phydnet, args.data_root, args.idx,
        args.n_frames_input, args.n_frames_output, device)
    results.append(phydnet_pred)

    # SimVP
    print("Loading SimVP...")
    ckpt_simvp = resolve_glob(args.ckpt_simvp)
    _, simvp_pred, _ = load_simvp(
        ckpt_simvp, args.data_root, args.idx,
        args.n_frames_input, args.n_frames_output, device)
    results.append(simvp_pred)

    # VMLSTM
    print("Loading VMLSTM...")
    ckpt_vmlstm = resolve_glob(args.ckpt_vmlstm)
    _, vmlstm_pred, _ = load_vmlstm(
        ckpt_vmlstm, args.data_root, args.idx,
        args.n_frames_input, args.n_frames_output,
        args.image_size, device)
    results.append(vmlstm_pred)

    # results layout:
    #   0: DMD pred
    #   1: ConvLSTM pred
    #   2: PhyDNet pred
    #   3: SimVP pred
    #   4: VMLSTM pred

    # Save individual output frames per method
    print("Saving individual frames...")
    for method_name, pred in zip(method_names[1:], results):
        frame_dir = os.path.join(args.output_dir, f'idx{args.idx}', method_name)
        os.makedirs(frame_dir, exist_ok=True)
        for i, frame in enumerate(pred):
            save_gray_frame(frame, os.path.join(frame_dir, f'{11 + i}.png'))

    # Generate consolidated GIF
    # all_preds: [DMD_pred, ConvLSTM_pred, PhyDNet_pred, SimVP_pred, VMLSTM_pred]
    all_preds = results
    # gt_np: ground truth (used for the GT column)
    gt_np = true_np

    gif_path = os.path.join(args.output_dir, f'comparison_idx{args.idx}.gif')
    show_video_gif_all_methods(
        input_np,
        all_preds,
        gt_np,
        method_names=method_names,
        out_path=gif_path,
        fps=args.fps
    )
    print(f"\nAll outputs saved to {args.output_dir}")
    print("Done!")


if __name__ == '__main__':
    main()
