"""
Run DMD on Moving Car test set and save inputs/trues/preds/metrics npy files
to work_dirs/Car_DmD/saved/, matching the format used by base_method.py.

Usage:
    python dmd/save_dmd_npy.py
    python dmd/save_dmd_npy.py --svd_rank 10 --data_root ./data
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
    T, C, H, W = input_frames.shape
    pred_channels = []
    for c in range(C):
        data = input_frames[:, c, :, :].reshape(T, H * W).T
        dmd = DMD(svd_rank=svd_rank, exact=True)
        dmd.fit(data)
        dmd.dmd_time['tend'] = dmd.original_time['tend'] + n_frames_output
        future = np.real(dmd.reconstructed_data[:, T:])
        future = np.clip(future, 0.0, 1.0)
        pred_channels.append(future.T.reshape(n_frames_output, H, W))
    return np.stack(pred_channels, axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--n_frames_input', type=int, default=10)
    parser.add_argument('--n_frames_output', type=int, default=10)
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--svd_rank', type=int, default=10)
    parser.add_argument('--metrics', type=str, nargs='+',
                        default=['mse', 'mae', 'rmse', 'ssim', 'psnr'])
    parser.add_argument('--save_dir', type=str, default='work_dirs/Car_DmD')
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

    all_inputs, all_preds, all_trues = [], [], []

    for i in tqdm(range(len(test_set)), desc='Running DMD'):
        input_frames, true_frames = test_set[i]
        input_np = input_frames.numpy()
        true_np = true_frames.numpy()
        pred_np = dmd_predict(input_np, n_frames_output=args.n_frames_output,
                              svd_rank=args.svd_rank)
        all_inputs.append(input_np)
        all_preds.append(pred_np)
        all_trues.append(true_np)

    inputs = np.stack(all_inputs, axis=0)
    preds = np.stack(all_preds, axis=0)
    trues = np.stack(all_trues, axis=0)

    eval_res, _ = metric(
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

    folder_path = os.path.join(args.save_dir, 'saved')
    os.makedirs(folder_path, exist_ok=True)

    np.save(os.path.join(folder_path, 'inputs.npy'), inputs)
    np.save(os.path.join(folder_path, 'trues.npy'), trues)
    np.save(os.path.join(folder_path, 'preds.npy'), preds)
    np.save(os.path.join(folder_path, 'metrics.npy'), eval_res)

    print(f"\nSaved npy files to {folder_path}")


if __name__ == '__main__':
    main()
