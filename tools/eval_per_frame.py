"""
Per-frame evaluation script.

Loads saved preds.npy / trues.npy produced by tools/test.py and computes
MSE, MAE, SSIM, PSNR for each future frame independently.

Usage:
    python tools/eval_per_frame.py --save_dir work_dirs/<ex_name>/saved
    python tools/eval_per_frame.py --save_dir work_dirs/<ex_name>/saved --mean 0.5 --std 0.5
    python tools/eval_per_frame.py --save_dir work_dirs/<ex_name>/saved --output results_per_frame.csv
"""

import argparse
import os
import sys
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    import cv2
    from skimage.metrics import structural_similarity as cal_ssim
except ImportError:
    cal_ssim = None
    print("Warning: skimage not found. SSIM will be skipped.")


# ---------------------------------------------------------------------------
# Per-sample, per-frame metric helpers
# ---------------------------------------------------------------------------

def mse_per_frame(pred, true):
    """pred/true: [N, T, C, H, W] -> [T]"""
    return np.mean((pred - true) ** 2, axis=(0, 2, 3, 4))


def mae_per_frame(pred, true):
    """pred/true: [N, T, C, H, W] -> [T]"""
    return np.mean(np.abs(pred - true), axis=(0, 2, 3, 4))


def psnr_single(pred, true, min_max_norm=True):
    """pred/true: single frame array."""
    mse = np.mean((pred.astype(np.float32) - true.astype(np.float32)) ** 2)
    if mse == 0:
        return float('inf')
    if min_max_norm:
        return 20.0 * np.log10(1.0 / np.sqrt(mse))
    else:
        return 20.0 * np.log10(255.0 / np.sqrt(mse))


def psnr_per_frame(pred, true):
    """pred/true: [N, T, C, H, W] -> [T]"""
    N, T = pred.shape[:2]
    result = np.zeros(T)
    for t in range(T):
        s = 0.0
        for b in range(N):
            s += psnr_single(pred[b, t], true[b, t])
        result[t] = s / N
    return result


def ssim_per_frame(pred, true, clip_range=(0, 1)):
    """pred/true: [N, T, C, H, W] -> [T]"""
    if cal_ssim is None:
        return None
    N, T = pred.shape[:2]
    pred_c = np.clip(pred, clip_range[0], clip_range[1])
    result = np.zeros(T)
    for t in range(T):
        s = 0.0
        for b in range(N):
            # swapaxes(0,2): [C,H,W] -> [W,H,C] (matches existing metric code)
            s += cal_ssim(
                pred_c[b, t].swapaxes(0, 2),
                true[b, t].swapaxes(0, 2),
                channel_axis=-1,
                data_range=clip_range[1] - clip_range[0],
            )
        result[t] = s / N
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description='Per-frame evaluation')
    parser.add_argument('--save_dir', type=str, required=True,
                        help='Path to the saved/ directory containing preds.npy and trues.npy')
    parser.add_argument('--mean', type=float, default=None,
                        help='Dataset mean for denormalization (optional)')
    parser.add_argument('--std', type=float, default=None,
                        help='Dataset std for denormalization (optional)')
    parser.add_argument('--metrics', nargs='+',
                        default=['mse', 'mae', 'ssim', 'psnr'],
                        choices=['mse', 'mae', 'ssim', 'psnr'],
                        help='Metrics to compute')
    parser.add_argument('--clip_min', type=float, default=0.0)
    parser.add_argument('--clip_max', type=float, default=1.0)
    parser.add_argument('--output', type=str, default=None,
                        help='Optional CSV file path to save results')
    return parser.parse_args()


def main():
    args = parse_args()

    preds_path = os.path.join(args.save_dir, 'preds.npy')
    trues_path = os.path.join(args.save_dir, 'trues.npy')

    if not os.path.exists(preds_path):
        raise FileNotFoundError(f"Not found: {preds_path}")
    if not os.path.exists(trues_path):
        raise FileNotFoundError(f"Not found: {trues_path}")

    pred = np.load(preds_path).astype(np.float32)
    true = np.load(trues_path).astype(np.float32)

    print(f"Loaded preds: {pred.shape}, trues: {true.shape}")
    # Expected shape: [N, T, C, H, W]
    assert pred.ndim == 5, f"Expected 5-D array [N,T,C,H,W], got {pred.shape}"
    assert pred.shape == true.shape

    # Denormalize if mean/std are provided
    if args.mean is not None and args.std is not None:
        pred = pred * args.std + args.mean
        true = true * args.std + args.mean
        print(f"Denormalized with mean={args.mean}, std={args.std}")

    T = pred.shape[1]
    print(f"Number of future frames: {T}\n")

    # Compute per-frame metrics
    results = {}
    if 'mse' in args.metrics:
        results['mse'] = mse_per_frame(pred, true)
    if 'mae' in args.metrics:
        results['mae'] = mae_per_frame(pred, true)
    if 'psnr' in args.metrics:
        results['psnr'] = psnr_per_frame(pred, true)
    if 'ssim' in args.metrics:
        ssim_vals = ssim_per_frame(pred, true, clip_range=(args.clip_min, args.clip_max))
        if ssim_vals is not None:
            results['ssim'] = ssim_vals

    # Print table
    metric_keys = list(results.keys())
    col_width = 12

    header = f"{'Frame':<8}" + "".join(f"{k.upper():>{col_width}}" for k in metric_keys)
    print(header)
    print("-" * len(header))

    rows = []
    for t in range(T):
        row_vals = [results[k][t] for k in metric_keys]
        row_str = f"{t+1:<8}" + "".join(f"{v:>{col_width}.6f}" for v in row_vals)
        print(row_str)
        rows.append([t + 1] + row_vals)

    # Print overall averages
    print("-" * len(header))
    avg_vals = [np.mean(results[k]) for k in metric_keys]
    avg_str = f"{'Mean':<8}" + "".join(f"{v:>{col_width}.6f}" for v in avg_vals)
    print(avg_str)

    # Save CSV if requested
    if args.output:
        import csv
        with open(args.output, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['frame'] + metric_keys)
            for row in rows:
                writer.writerow(row)
            writer.writerow(['mean'] + avg_vals)
        print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
