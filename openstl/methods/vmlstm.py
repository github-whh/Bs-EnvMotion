import torch
import torch.nn as nn
from openstl.models import VMLSTM_Model
from .base_method import Base_method


class VMLSTM(Base_method):
    def __init__(self, **args):
        super(VMLSTM, self).__init__(**args)

    def _build_model(self, **args):
        """Build VMLSTM model"""
        args_obj = type('Args', (), args)()
        return VMLSTM_Model(args_obj)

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

        # Scheduled Sampling: linearly increase sampling ratio from 0 to 0.8
        # during the first 60% of training steps
        use_scheduled_sampling = getattr(self.hparams, 'use_scheduled_sampling', True)
        max_sampling_ratio = 0.8
        warmup_ratio = 0.6

        if not use_scheduled_sampling:
            sampling_ratio = 0 # 0->teacher forcing, 1->free training
        elif hasattr(self.trainer, 'max_steps') and self.trainer.max_steps > 0:
            total_steps = self.trainer.max_steps
            current_step = self.global_step
            warmup_steps = int(total_steps * warmup_ratio)
            sampling_ratio = min(max_sampling_ratio,
                                max_sampling_ratio * current_step / warmup_steps)
        else:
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
        self.log('sampling_ratio', sampling_ratio, on_step=True, on_epoch=True, prog_bar=True)

        return loss
