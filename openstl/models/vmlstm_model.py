import torch
import torch.nn as nn

from openstl.modules import MSTConvert


class VMLSTM_Model(nn.Module):
    def __init__(self, configs, **kwargs):
        super(VMLSTM_Model, self).__init__()
        T, C, H, W = configs.in_shape
        assert H == W, 'Only support H = W for image input'
        self.configs = configs
        self.ST = MSTConvert(img_size=H, patch_size=configs.patch_size, in_chans=C,
                             embed_dim=configs.embed_dim, depths=configs.depths,
                             num_heads=configs.num_heads, window_size=configs.window_size,
                             drop_rate=configs.drop_rate, attn_drop_rate=configs.attn_drop_rate,
                             drop_path_rate=configs.drop_path_rate,
                             rnn_type=getattr(configs, 'rnn_type', 'lstm'), **kwargs)
        self.MSE_criterion = nn.MSELoss()

    def forward(self, frames_tensor, **kwargs):
        # [batch, length, height, width, channel] -> [batch, length, channel, height, width]
        T, C, H, W = self.configs.in_shape
        total_T = frames_tensor.shape[1]
        frames = frames_tensor.permute(0, 1, 4, 2, 3).contiguous()

        input_frames = frames[:, :T]
        target_frames = frames[:, T:]
        states = None
        next_frames = []
        last_frame = input_frames[:, -1]

        # Get scheduled sampling parameter
        sampling_ratio = kwargs.get('sampling_ratio', 0.0)

        for i in range(T):
            input_frame = input_frames[:, i]  # 永远使用真实输入
            output, states = self.ST(input_frame, states)
            next_frames.append(output)

        last_frame = output
        for i in range(total_T - T - 1):
            if self.training and torch.rand(1).item() >= sampling_ratio:
                current_input = frames[:, T + i]
            elif self.training and torch.rand(1).item() < sampling_ratio:
                current_input = last_frame.detach()
            else:
                current_input = last_frame.detach()
            output, states = self.ST(current_input, states)
            next_frames.append(output)
            last_frame = output

        # [length, batch, channel, height, width] -> [batch, length, height, width, channel]
        next_frames = torch.stack(next_frames, dim=0).permute(1, 0, 3, 4, 2).contiguous()
        if kwargs.get('return_loss', True):
            loss = self.MSE_criterion(next_frames, frames_tensor[:, 1:])
        else:
            loss = None

        return next_frames, loss
