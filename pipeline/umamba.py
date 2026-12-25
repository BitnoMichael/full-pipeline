"""
U-Mamba (вариант "Bot") из TIPs на чистом PyTorch, только для инференса.

Структура модулей и имена параметров повторяют nnunetv2/nets/UMambaBot_3d.py из https://github.com/TaoZhong11/TIPs
(Apache-2.0, основано на https://github.com/bowang-lab/U-Mamba), поэтому веса TIPs загружаются без переименований.

Слой Mamba в оригинале берётся из mamba-ssm и требует сборки CUDA-расширений под конкретную видеокарту. В этой сети он
стоит один раз, в самом узком месте, и видит 4*4*4 = 64 токена. На такой длине рекуррентность
    h_t = exp(d_t * A) * h_{t-1} + d_t * B_t * u_t
выгоднее раскрыть в сумму
    h_t = sum_{s<=t} exp(A * (D_t - D_s)) * d_s * B_s * u_s,   D_t = d_1 + ... + d_t
и посчитать обычными операциями. Это та же формула, что в selective_scan_ref из mamba-ssm.
"""
import math
from typing import List, Sequence

import torch
from dynamic_network_architectures.building_blocks.residual import BasicBlockD
from torch import nn
from torch.nn import functional as F

NORM_KWARGS = {'eps': 1e-5, 'affine': True}
NONLIN_KWARGS = {'inplace': True}


def selective_scan(u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor,
                   D: torch.Tensor) -> torch.Tensor:
    """
    u, delta: (b, d, l); A: (d, n), отрицательная; B, C: (b, n, l); D: (d). Возвращает (b, d, l).
    delta уже после softplus.
    """
    length = u.shape[-1]
    if length > 256:
        return _selective_scan_loop(u, delta, A, B, C, D)
    total = delta.cumsum(-1)                                                       # D_t
    # (b, d, t, s): D_t - D_s >= 0 при s <= t; верхний треугольник обнуляется
    lag = (total[..., :, None] - total[..., None, :]).clamp_(min=0)
    mask = torch.ones(length, length, dtype=torch.bool, device=u.device).tril()
    source = delta * u                                                             # (b, d, s)
    y = torch.zeros_like(u)
    for n in range(A.shape[1]):                                                    # по состояниям: меньше памяти
        kernel = torch.exp(lag * A[:, n][None, :, None, None]) * mask              # (b, d, t, s)
        h = torch.matmul(kernel, (source * B[:, n][:, None, :])[..., None])[..., 0]
        y = y + h * C[:, n][:, None, :]
    return y + u * D[None, :, None]


def _selective_scan_loop(u, delta, A, B, C, D):
    """Прямая рекуррентность: на случай патчей, у которых узкое место длиннее 256 токенов."""
    h = torch.zeros((*u.shape[:2], A.shape[1]), dtype=u.dtype, device=u.device)
    out = []
    for t in range(u.shape[-1]):
        d = delta[..., t, None]
        h = torch.exp(d * A) * h + d * B[:, None, :, t] * u[..., t, None]
        out.append((h * C[:, None, :, t]).sum(-1))
    return torch.stack(out, -1) + u * D[None, :, None]


class Mamba(nn.Module):
    """mamba_ssm.Mamba (v1) для инференса: те же параметры, без CUDA-расширений."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        self.A_log = nn.Parameter(torch.zeros(self.d_inner, d_state))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:                       # (b, l, d_model)
        length = hidden.shape[1]
        x, z = self.in_proj(hidden).transpose(1, 2).chunk(2, dim=1)                # (b, d_inner, l)
        x = F.silu(self.conv1d(x)[..., :length])
        dt, B, C = self.x_proj(x.transpose(1, 2)).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt)).transpose(1, 2)
        y = selective_scan(x, delta, -torch.exp(self.A_log), B.transpose(1, 2), C.transpose(1, 2), self.D)
        return self.out_proj((y * F.silu(z)).transpose(1, 2))


class MambaLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # как в TIPs: этот слой всегда считается в float32, даже под autocast
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            tokens = x.flatten(2).transpose(1, 2)
            return self.mamba(self.norm(tokens)).transpose(1, 2).reshape(x.shape)


class BasicResBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, kernel_size: Sequence[int], stride=1):
        super().__init__()
        padding = [k // 2 for k in kernel_size]
        self.conv1 = nn.Conv3d(input_channels, output_channels, kernel_size, stride=stride, padding=padding)
        self.norm1 = nn.InstanceNorm3d(output_channels, **NORM_KWARGS)
        self.act1 = nn.LeakyReLU(**NONLIN_KWARGS)
        self.conv2 = nn.Conv3d(output_channels, output_channels, kernel_size, padding=padding)
        self.norm2 = nn.InstanceNorm3d(output_channels, **NORM_KWARGS)
        self.act2 = nn.LeakyReLU(**NONLIN_KWARGS)
        self.conv3 = nn.Conv3d(input_channels, output_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        y = self.norm2(self.conv2(self.act1(self.norm1(self.conv1(x)))))
        y += self.conv3(x)
        return self.act2(y)


def _stage(input_channels: int, output_channels: int, kernel_size, stride, n_blocks: int) -> nn.Sequential:
    return nn.Sequential(
        BasicResBlock(input_channels, output_channels, kernel_size, stride),
        *[BasicBlockD(nn.Conv3d, output_channels, output_channels, kernel_size, 1, conv_bias=True,
                      norm_op=nn.InstanceNorm3d, norm_op_kwargs=NORM_KWARGS,
                      nonlin=nn.LeakyReLU, nonlin_kwargs=NONLIN_KWARGS) for _ in range(n_blocks - 1)])


class UpsampleLayer(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, scale):
        super().__init__()
        self.conv = nn.Conv3d(input_channels, output_channels, kernel_size=1)
        self.scale = tuple(float(s) for s in scale)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=self.scale, mode='nearest'))


class Encoder(nn.Module):
    def __init__(self, input_channels: int, features: List[int], kernels, strides, n_blocks: List[int]):
        super().__init__()
        self.stem = _stage(input_channels, features[0], kernels[0], 1, n_blocks[0])
        inputs = [features[0], *features[:-1]]
        self.stages = nn.Sequential(*[_stage(i, o, k, s, n)
                                      for i, o, k, s, n in zip(inputs, features, kernels, strides, n_blocks)])

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips


class Decoder(nn.Module):
    def __init__(self, encoder: Encoder, features: List[int], kernels, strides, n_blocks: List[int],
                 num_classes: int):
        super().__init__()
        self.encoder = encoder                       # в чекпойнтах TIPs энкодер записан и под decoder.encoder.*
        stages, ups, heads = [], [], []
        for s in range(1, len(features)):
            below, skip = features[-s], features[-(s + 1)]
            ups.append(UpsampleLayer(below, skip, strides[-s]))
            stages.append(_stage(2 * skip, skip, kernels[-(s + 1)], 1, n_blocks[s - 1]))
            heads.append(nn.Conv3d(skip, num_classes, 1))
        self.stages = nn.ModuleList(stages)
        self.upsample_layers = nn.ModuleList(ups)
        self.seg_layers = nn.ModuleList(heads)       # нужен только последний, остальные есть в чекпойнте

    def forward(self, skips):
        x = skips[-1]
        for s, (up, stage) in enumerate(zip(self.upsample_layers, self.stages)):
            x = stage(torch.cat((up(x), skips[-(s + 2)]), 1))
        return self.seg_layers[-1](x)


class UMambaBot(nn.Module):
    def __init__(self, input_channels: int, num_classes: int, features: List[int], kernels, strides,
                 n_blocks_encoder: List[int], n_blocks_decoder: List[int]):
        super().__init__()
        n = len(features)
        # так в TIPs: в глубокой половине сети по одному блоку независимо от plans.json
        enc = [1 if s >= math.ceil(n / 2) else b for s, b in enumerate(n_blocks_encoder)]
        dec = [1 if s >= math.ceil((n - 1) / 2 + 0.5) else b for s, b in enumerate(n_blocks_decoder)]
        self.encoder = Encoder(input_channels, features, kernels, strides, enc)
        self.mamba_layer = MambaLayer(features[-1])
        self.decoder = Decoder(self.encoder, features, kernels, strides, dec, num_classes)

    def forward(self, x):
        skips = self.encoder(x)
        skips[-1] = self.mamba_layer(skips[-1])
        return self.decoder(skips)


def build_umamba_bot(plans: dict, configuration: str, input_channels: int, num_classes: int) -> UMambaBot:
    """plans: содержимое plans.json как есть (старый формат nnU-Net v2, которым обучены сети TIPs)."""
    c = plans['configurations'][configuration]
    n = len(c['conv_kernel_sizes'])
    features = [min(c['UNet_base_num_features'] * 2 ** i, c['unet_max_num_features']) for i in range(n)]
    return UMambaBot(input_channels, num_classes, features, c['conv_kernel_sizes'], c['pool_op_kernel_sizes'],
                     c['n_conv_per_stage_encoder'], c['n_conv_per_stage_decoder'])
