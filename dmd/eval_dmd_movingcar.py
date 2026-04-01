"""
DMD evaluation on Moving Car test set.
Computes MSE, MAE, RMSE, SSIM, PSNR using OpenSTL's metric function.

Usage:
    python dmd/eval_dmd_movingcar.py
    python dmd/eval_dmd_movingcar.py --svd_rank 10 --data_root ./data
"""
import os
import sys
import argparse
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openstl.datasets.dataloader_moving_car import MovingCar
from openstl.core.metrics import metric

try:
    from pydmd import DMD
except ImportError:
    raise ImportError("PyDMD not found. Install with: pip install pydmd")


def dmd_predict(input_frames, n_frames_output=10, svd_rank=10):
    """
    Fit DMD on input frames and forecast future frames.

    Args:
        input_frames: numpy array (T, C, H, W), values in [0, 1]
        n_frames_output: number of future frames to predict
        svd_rank: DMD truncation rank (0 = auto)

    Returns:
        pred_frames: numpy array (n_frames_output, C, H, W)
    """
    T, C, H, W = input_frames.shape
    pred_channels = []

    for c in range(C):
        data = input_frames[:, c, :, :].reshape(T, H * W).T  # (H*W, T)
        dmd = DMD(svd_rank=svd_rank, exact=True)
        dmd.fit(data)
        dmd.dmd_time['tend'] = dmd.original_time['tend'] + n_frames_output
        future = np.real(dmd.reconstructed_data[:, T:])  # (H*W, n_frames_output)
        future = np.clip(future, 0.0, 1.0)
        pred_channels.append(future.T.reshape(n_frames_output, H, W))

    return np.stack(pred_channels, axis=1)  # (n_frames_output, C, H, W)


def main():
    parser = argparse.ArgumentParser(description='Evaluate DMD on Moving Car test set')
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--n_frames_input', type=int, default=10)
    parser.add_argument('--n_frames_output', type=int, default=10)
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--svd_rank', type=int, default=10, help='DMD SVD rank (0=auto)')
    parser.add_argument('--metrics', type=str, nargs='+',
                        default=['mse', 'mae', 'rmse', 'ssim', 'psnr'],
                        help='Metrics to compute')
    parser.add_argument('--save_results', action='store_true',
                        help='Save per-sample results to dmd/results.npz')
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

    print(f"Test set size: {len(test_set)} samples")
    print(f"DMD svd_rank={args.svd_rank}, metrics={args.metrics}\n")

    all_preds, all_trues = [], []

    for i in tqdm(range(len(test_set)), desc='Running DMD'):
        input_frames, true_frames = test_set[i]
        input_np = input_frames.numpy()   # (T_in, C, H, W)
        true_np = true_frames.numpy()     # (T_out, C, H, W)

        pred_np = dmd_predict(input_np, n_frames_output=args.n_frames_output,
                              svd_rank=args.svd_rank)

        all_preds.append(pred_np)
        all_trues.append(true_np)

    # Stack to (N, T, C, H, W) as required by metric()
    preds = np.stack(all_preds, axis=0)
    trues = np.stack(all_trues, axis=0)

    print(f"\npreds shape: {preds.shape}, trues shape: {trues.shape}")

    eval_res, eval_log = metric(
        preds, trues,
        mean=None, std=None,
        metrics=args.metrics,
        clip_range=[0, 1],
        spatial_norm=False,
        return_log=True
    )

    print("\n=== DMD Evaluation Results ===")
    for k, v in eval_res.items():
        print(f"  {k.upper():8s}: {v:.6f}")

    if args.save_results:
        out_path = os.path.join(os.path.dirname(__file__), 'results.npz')
        np.savez(out_path, preds=preds, trues=trues, **eval_res)
        print(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
