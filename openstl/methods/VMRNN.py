import torch
import torch.nn as nn
from openstl.models import VMRNN_D_Model, VMRNN_B_Model
from .base_method import Base_method


class VMRNN_D(Base_method):
    def __init__(self, **args):
        super(VMRNN_D, self).__init__(**args)
        
    def _build_model(self, **args):
        """Build VMRNN_D model"""
        depths_downsample = [int(x) for x in args['depths_downsample'].split(',')]
        depths_upsample = [int(x) for x in args['depths_upsample'].split(',')]
        num_heads = [int(x) for x in args['num_heads'].split(',')]
        
        # Convert args dict to object for passing to model
        args_obj = type('Args', (), args)()
        return VMRNN_D_Model(depths_downsample, depths_upsample, num_heads, args_obj)
    
    def forward(self, batch_x, batch_y):
        """Forward pass"""
        test_ims = torch.cat([batch_x, batch_y], dim=1).permute(0, 1, 3, 4, 2).contiguous()
        img_gen, _ = self.model(test_ims, return_loss=False)
        pred_y = img_gen[:, -self.hparams.aft_seq_length:].permute(0, 1, 4, 2, 3).contiguous()
        return pred_y
        
    def training_step(self, batch, batch_idx):
        """Training step"""
        batch_x, batch_y = batch
        
        # Concatenate input and target
        ims = torch.cat([batch_x, batch_y], dim=1).permute(0, 1, 3, 4, 2).contiguous()
        
        # Forward pass (using model's internal loss)
        img_gen, loss = self.model(ims)
        
        # Log loss
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        
        return loss


class VMRNN_B(Base_method):
    def __init__(self, **args):
        super(VMRNN_B, self).__init__(**args)

    def _build_model(self, **args):
        """Build VMRNN_B model"""
        args_obj = type('Args', (), args)()
        return VMRNN_B_Model(args_obj)

    def forward(self, batch_x, batch_y):
        """Forward pass"""
        test_ims = torch.cat([batch_x, batch_y], dim=1).permute(0, 1, 3, 4, 2).contiguous()
        img_gen, _ = self.model(test_ims, return_loss=False)
        pred_y = img_gen[:, -self.hparams.aft_seq_length:].permute(0, 1, 4, 2, 3).contiguous()
        return pred_y

    def training_step(self, batch, batch_idx):
        """Training step"""
        batch_x, batch_y = batch

        # Concatenate input and target
        ims = torch.cat([batch_x, batch_y], dim=1).permute(0, 1, 3, 4, 2).contiguous()

        # 计算 Scheduled Sampling 采样率（线性增长）
        # 从 0 逐渐增长到 0.5，在训练的前 60% 完成增长
        use_scheduled_sampling = getattr(self.hparams, 'use_scheduled_sampling', True)
        max_sampling_ratio = 0.5
        warmup_ratio = 0.6  # 前 60% 的训练步数用于 warm-up

        if not use_scheduled_sampling:
            sampling_ratio = 0
        elif hasattr(self.trainer, 'max_steps') and self.trainer.max_steps > 0:
            total_steps = self.trainer.max_steps
            current_step = self.global_step
            warmup_steps = int(total_steps * warmup_ratio)
            sampling_ratio = min(max_sampling_ratio,
                                max_sampling_ratio * current_step / warmup_steps)
        else:
            # 如果没有 max_steps，使用 epoch 计数
            if hasattr(self.trainer, 'max_epochs') and self.trainer.max_epochs > 0:
                total_epochs = self.trainer.max_epochs
                current_epoch = self.current_epoch
                warmup_epochs = int(total_epochs * warmup_ratio)
                sampling_ratio = min(max_sampling_ratio,
                                    max_sampling_ratio * current_epoch / max(warmup_epochs, 1))
            else:
                sampling_ratio = 0.0

        # Forward pass (using model's internal loss)
        img_gen, loss = self.model(ims, sampling_ratio=sampling_ratio)

        # Log loss and sampling ratio
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('sampling_ratio', sampling_ratio, on_step=False, on_epoch=True, prog_bar=False)

        return loss
