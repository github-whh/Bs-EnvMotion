import cv2
import numpy as np
import os
import random
from glob import glob

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from openstl.datasets.utils import create_loader


def load_car_data_paths(root, is_train=True, train_ratio=0.8):
    """
    Load all car frame paths from the directory structure.
    
    Args:
        root: Path to the data root (e.g., './data/moving_car')
        is_train: Whether to load training or test set
        train_ratio: Ratio of training data (default: 0.8)
    
    Returns:
        List of tuples containing (building_id, trajectory_id, car_id, frame_paths)
    """
    data_root = os.path.join(root, 'Frames_output_png')
    all_sequences = []
    
    # Iterate through all buildings
    for building_id in range(401):  # building0 to building400
        building_path = os.path.join(data_root, f'building{building_id}')
        if not os.path.exists(building_path):
            continue
            
        # Iterate through trajectories
        for trajectory_id in range(2):  # trajectory0 and trajectory1
            trajectory_path = os.path.join(building_path, f'trajectory{trajectory_id}')
            if not os.path.exists(trajectory_path):
                continue
                
            # Iterate through cars
            for car_id in range(20):  # car0 to car19
                car_path = os.path.join(trajectory_path, f'car{car_id}')
                if not os.path.exists(car_path):
                    continue
                
                # Get all frames for this car
                frame_paths = sorted(glob(os.path.join(car_path, 'frame_*.png')))
                
                if len(frame_paths) == 20:  # Ensure we have all 20 frames
                    all_sequences.append({
                        'building_id': building_id,
                        'trajectory_id': trajectory_id,
                        'car_id': car_id,
                        'frame_paths': frame_paths
                    })
    
    # Shuffle and split into train/test
    random.seed(42)
    random.shuffle(all_sequences)
    
    split_idx = int(len(all_sequences) * train_ratio)
    if is_train:
        return all_sequences[:split_idx]
    else:
        return all_sequences[split_idx:]


class MovingCar(Dataset):
    """Moving Car Dataset
    
    Args:
        data_root (str): Path to the dataset root (e.g., './data/moving_car').
        is_train (bool): Whether to use the train or test set.
        n_frames_input (int): The number of input video frames.
        n_frames_output (int): The number of prediction video frames.
        image_size (int): Input resolution of the data (frames will be resized to this).
        transform: Optional transform to be applied.
        use_augment (bool): Whether to use augmentations (defaults to False).
        train_ratio (float): Ratio of training data (default: 0.8).
    """

    def __init__(self, root, is_train=True,
                 n_frames_input=10, n_frames_output=10, image_size=64,
                 transform=None, use_augment=False, train_ratio=0.8):
        super(MovingCar, self).__init__()

        self.is_train = is_train
        self.n_frames_input = n_frames_input
        self.n_frames_output = n_frames_output
        self.n_frames_total = self.n_frames_input + self.n_frames_output
        self.transform = transform
        self.use_augment = use_augment
        self.image_size = image_size
        
        # Load all sequences
        self.sequences = load_car_data_paths(root, is_train, train_ratio)
        self.length = len(self.sequences)
        
        print(f"Loaded {self.length} sequences for {'training' if is_train else 'testing'}")
        self.data_name = 'movingcar'
        self.mean = 0
        self.std = 1

    def load_sequence(self, sequence_info):
        """Load a sequence of frames from disk"""
        frame_paths = sequence_info['frame_paths']
        total_frames = len(frame_paths)
        
        # Make sure we have enough frames
        assert total_frames >= self.n_frames_total, \
            f"Sequence has {total_frames} frames but need {self.n_frames_total}"
        
        # Load frames
        frames = []
        for i in range(self.n_frames_total):
            frame = cv2.imread(frame_paths[i], cv2.IMREAD_GRAYSCALE)
            
            # Resize to target size
            if frame.shape[0] != self.image_size or frame.shape[1] != self.image_size:
                frame = cv2.resize(frame, (self.image_size, self.image_size), 
                                 interpolation=cv2.INTER_LINEAR)
            
            frames.append(frame)
        
        # Stack frames: (T, H, W, C)
        frames = np.stack(frames, axis=0)
        
        return frames

    def _augment_seq(self, imgs, crop_scale=0.94):
        """Augmentations for video"""
        _, _, h, w = imgs.shape  # original shape, e.g., [20, 3, 64, 64]
        imgs = F.interpolate(imgs, scale_factor=1 / crop_scale, mode='bilinear')
        _, _, ih, iw = imgs.shape
        
        # Random Crop
        x = np.random.randint(0, ih - h + 1)
        y = np.random.randint(0, iw - w + 1)
        imgs = imgs[:, :, x:x+h, y:y+w]
        
        # Random Flip
        if random.randint(0, 1):
            imgs = torch.flip(imgs, dims=(3,))  # horizontal flip
        
        # Random rotation (0, 90, 180, 270 degrees)
        if random.randint(0, 1):
            k = random.randint(1, 3)  # rotate 90, 180, or 270 degrees
            imgs = torch.rot90(imgs, k, dims=(2, 3))
        
        return imgs

    def __getitem__(self, idx):
        sequence_info = self.sequences[idx]
        
        # Load frames: (T, H, W, C)
        images = self.load_sequence(sequence_info)
        images = np.expand_dims(images, axis=-1)
        # Convert to (T, C, H, W) and normalize to [0, 1]
        images = images.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        
        # Split into input and output
        input_frames = images[:self.n_frames_input]
        output_frames = images[self.n_frames_input:self.n_frames_total]
        
        # Convert to torch tensors
        input_frames = torch.from_numpy(input_frames).contiguous().float()
        output_frames = torch.from_numpy(output_frames).contiguous().float()
        
        # Apply augmentations if needed
        if self.use_augment and self.is_train:
            imgs = self._augment_seq(
                torch.cat([input_frames, output_frames], dim=0), 
                crop_scale=0.94
            )
            input_frames = imgs[:self.n_frames_input, ...]
            output_frames = imgs[self.n_frames_input:self.n_frames_total, ...]
        
        return input_frames, output_frames

    def __len__(self):
        return self.length


def load_data(batch_size, val_batch_size, data_root, num_workers=4, data_name='movingcar',
              pre_seq_length=10, aft_seq_length=10, in_shape=[10, 1, 256, 256],
              distributed=False, use_augment=False, use_prefetcher=False, 
              drop_last=False, train_ratio=0.8):
    """
    Load Moving Car dataset.
    
    Args:
        batch_size: Batch size for training
        val_batch_size: Batch size for validation/testing
        data_root: Root directory of the dataset (e.g., './data/moving_car')
        num_workers: Number of workers for data loading
        pre_seq_length: Number of input frames
        aft_seq_length: Number of output frames
        in_shape: Input shape [T, C, H, W]
        distributed: Whether to use distributed training
        use_augment: Whether to use data augmentation
        use_prefetcher: Whether to use data prefetcher
        drop_last: Whether to drop last incomplete batch
        train_ratio: Ratio of training data
    
    Returns:
        dataloader_train, dataloader_vali, dataloader_test
    """
    
    image_size = in_shape[-1] if in_shape is not None else 64
    data_root = data_root + '/' + data_name
    train_set = MovingCar(
        root=data_root,
        is_train=True,
        n_frames_input=pre_seq_length,
        n_frames_output=aft_seq_length,
        image_size=image_size,
        use_augment=use_augment,
        train_ratio=train_ratio
    )
    
    test_set = MovingCar(
        root=data_root,
        is_train=False,
        n_frames_input=pre_seq_length,
        n_frames_output=aft_seq_length,
        image_size=image_size,
        use_augment=False,
        train_ratio=train_ratio
    )

    dataloader_train = create_loader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        is_training=True,
        pin_memory=True,
        drop_last=True,
        num_workers=num_workers,
        persistent_workers=True,
        distributed=distributed,
        use_prefetcher=use_prefetcher
    )
    
    dataloader_vali = create_loader(
        test_set,
        batch_size=val_batch_size,
        shuffle=False,
        is_training=False,
        pin_memory=True,
        drop_last=drop_last,
        num_workers=num_workers,
        distributed=distributed,
        use_prefetcher=use_prefetcher
    )
    
    dataloader_test = create_loader(
        test_set,
        batch_size=val_batch_size,
        shuffle=False,
        is_training=False,
        pin_memory=True,
        drop_last=drop_last,
        num_workers=num_workers,
        distributed=distributed,
        use_prefetcher=use_prefetcher
    )

    return dataloader_train, dataloader_vali, dataloader_test


if __name__ == '__main__':
    
    # Test the dataloader
    print("Testing Moving Car DataLoader...")
    print("="*50)
    
    dataloader_train, dataloader_vali, dataloader_test = load_data(
        batch_size=16,
        val_batch_size=4,
        data_root='./data',
        num_workers=4,
        data_name='movingcar',
        pre_seq_length=10,
        aft_seq_length=10,
        in_shape=[10, 1, 256, 256],
        distributed=False,
        use_augment=True,
        use_prefetcher=False,
        train_ratio=0.8
    )

    print(f"\nDataLoader Statistics:")
    print(f"Training batches: {len(dataloader_train)}")
    print(f"Validation batches: {len(dataloader_vali)}")
    print(f"Test batches: {len(dataloader_test)}")
    print("="*50)
    
    # Test training dataloader
    print("\nTesting Training DataLoader:")
    for i, (input_frames, output_frames) in enumerate(dataloader_train):
        print(f"Batch {i}:")
        print(f"  Input shape: {input_frames.shape}")  # [B, T_in, C, H, W]
        print(f"  Output shape: {output_frames.shape}")  # [B, T_out, C, H, W]
        print(f"  Input range: [{input_frames.min():.3f}, {input_frames.max():.3f}]")
        print(f"  Output range: [{output_frames.min():.3f}, {output_frames.max():.3f}]")
        if i >= 2:  # Show first 3 batches
            break
    
    print("\n" + "="*50)
    # Test validation dataloader
    print("\nTesting Validation DataLoader:")
    for i, (input_frames, output_frames) in enumerate(dataloader_vali):
        print(f"Batch {i}:")
        print(f"  Input shape: {input_frames.shape}")
        print(f"  Output shape: {output_frames.shape}")
        if i >= 1:  # Show first 2 batches
            break
    
    print("\n" + "="*50)
    print("\nDataLoader test completed successfully!")