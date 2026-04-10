import torch
import math
import torch.nn as nn
from functools import partial
from timm.models.swin_transformer import PatchEmbed
from timm.models.layers import to_2tuple
from .vmamba import VSSBlock, SS2D
from typing import Callable


class VMLSTMCell(nn.Module):
    def __init__(self, hidden_dim, input_resolution, num_heads, window_size, depth,
                 drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm, d_state=16, rnn_type='lstm', **kwargs):
        """
        Args:
        hidden_dim: Dimension of the hidden layer.
        input_resolution: Tuple of the input resolution.
        num_heads: Number of attention heads.
        window_size: Size of the attention window.
        depth: Depth of the cell.
        drop, attn_drop, drop_path: Parameters for VSB.
        norm_layer: Normalization layer.
        d_state: State dimension for SS2D in VSB.
        rnn_type: 'lstm' (default) or 'rnn'.
        """
        super(VMLSTMCell, self).__init__()
        self.rnn_type = rnn_type.lower()

        self.VSBs = nn.ModuleList(
            VSB(hidden_dim=hidden_dim, input_resolution=input_resolution,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer, attn_drop_rate=attn_drop,
                d_state=d_state, **kwargs)
            for i in range(depth))

        if self.rnn_type == 'lstm':
            self.gate_proj = nn.Linear(hidden_dim, hidden_dim * 4)
        elif self.rnn_type == 'rnn':
            self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        else:
            raise ValueError(f"Unsupported rnn_type: '{self.rnn_type}'. Choose 'lstm' or 'rnn'.")

    def forward(self, xt, hidden_states):
        if hidden_states is None:
            B, L, C = xt.shape
            hx = torch.zeros(B, L, C).to(xt.device)
            cx = torch.zeros(B, L, C).to(xt.device)
        else:
            hx, cx = hidden_states

        outputs = []
        for index, layer in enumerate(self.VSBs):
            if index == 0:
                x = layer(xt, hx)
                outputs.append(x)
            else:
                x = layer(outputs[-1], hx)
                outputs.append(x)

        o_t = outputs[-1]

        if self.rnn_type == 'lstm':
            gates = self.gate_proj(o_t)
            i_t, f_t, g_t, o_gate = gates.chunk(4, dim=-1)
            i_t = torch.sigmoid(i_t)
            f_t = torch.sigmoid(f_t)
            g_t = torch.tanh(g_t)
            o_gate = torch.sigmoid(o_gate)
            Ct = f_t * cx + i_t * g_t
            Ht = o_gate * torch.tanh(Ct)
        else:  # rnn
            Ht = torch.tanh(self.gate_proj(o_t))
            Ct = Ht

        return Ht, (Ht, Ct)


class VSB(VSSBlock):
    def __init__(
        self,
        hidden_dim: int = 0,
        input_resolution: tuple = (224, 224),
        drop_path: float = 0,
        norm_layer: Callable[..., nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
        mlp_ratio: float = 4.0,
        **kwargs
    ):
        super().__init__(
            hidden_dim=hidden_dim,
            input_resolution=input_resolution,
            drop_path=drop_path,
            norm_layer=norm_layer,
            attn_drop_rate=attn_drop_rate,
            d_state=d_state,
            **kwargs
        )
        self.linear = nn.Linear(hidden_dim * 2, hidden_dim)
        self.input_resolution = input_resolution

        self.ln_2 = norm_layer(hidden_dim)
        mlp_hidden_dim = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, hidden_dim),
        )

    def forward(self, x, hx=None):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.ln_1(x)

        if hx is not None:
            hx = self.ln_1(hx)
            x = torch.cat((x, hx), dim=-1)
            x = self.linear(x)

        x = x.view(B, H, W, C)

        x = self.drop_path(self.self_attention(x))

        x = x.view(B, H * W, C)
        x = shortcut + x

        x = x + self.drop_path(self.mlp(self.ln_2(x)))

        return x


class PatchInflated(nn.Module):
    def __init__(self, in_chans, embed_dim, input_resolution, patch_size, stride=2, padding=1, output_padding=1):
        super(PatchInflated, self).__init__()
        self.input_resolution = input_resolution
        self.patch_size = patch_size

        stride = to_2tuple(stride)
        padding = to_2tuple(padding)
        output_padding = to_2tuple(output_padding)

        self.Conv = nn.ConvTranspose2d(in_channels=embed_dim, out_channels=in_chans, kernel_size=(3, 3),
                                       stride=stride, padding=padding, output_padding=output_padding)

        modules = []
        num_upsample = int(math.log2(patch_size)) - 1
        for _ in range(num_upsample):
            modules.append(nn.ConvTranspose2d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=(3, 3),
                                              stride=stride, padding=padding, output_padding=output_padding))
            modules.append(nn.GroupNorm(16, embed_dim))
            modules.append(nn.LeakyReLU(0.2, inplace=True))

        self.Conv_ = nn.Sequential(*modules)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C).permute(0, 3, 1, 2)

        if self.patch_size > 2:
            x = self.Conv_(x)
        x = self.Conv(x)
        return x


class MSTConvert(nn.Module):
    def __init__(self, img_size, patch_size, in_chans, embed_dim, depths, num_heads,
                 window_size, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, d_state=16, flag=2, rnn_type='lstm'):
        super(MSTConvert, self).__init__()

        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                      in_chans=in_chans, embed_dim=embed_dim,
                                      norm_layer=norm_layer)
        patches_resolution = self.patch_embed.grid_size

        self.patch_inflated = PatchInflated(in_chans=in_chans, embed_dim=embed_dim,
                                            input_resolution=patches_resolution, patch_size=patch_size)

        self.layer = VMLSTMCell(hidden_dim=embed_dim,
                                   input_resolution=(patches_resolution[0], patches_resolution[1]),
                                   depth=depths, num_heads=num_heads,
                                   window_size=window_size, drop=drop_rate,
                                   attn_drop=attn_drop_rate, drop_path=drop_path_rate,
                                   norm_layer=norm_layer, d_state=d_state, flag=flag,
                                   rnn_type=rnn_type)

    def forward(self, x, h=None):
        x = self.patch_embed(x)

        x, hidden_state = self.layer(x, h)

        x = torch.sigmoid(self.patch_inflated(x))

        return x, hidden_state
