"""Configurable residual U-Net encoder/decoder for CHM-VN.

The network is built dynamically from ``encoder_channels`` and
``num_pool_layers`` so both the new CineVN-style topology
(``[16, 32, 64]``, 2 pooling layers) and the legacy reproducible topology
(``[16, 24, 32, 48]``, 3 pooling layers) are produced by the same code path.

Topology for ``encoder_channels=[16, 32, 64], num_pool_layers=2``::

    Input      [B, 2, H, W]            (complex_ri) / [B, 1, H, W] (magnitude)
    Encoder0   [B, 16, H, W]           stem residual conv block
    Down1      [B, 32, ceil/floor(H/2), ...]  AvgPool2d(2) + residual block
    Down2      [B, 64, H/4, W/4]       AvgPool2d(2) + residual block
    Bottleneck [B, 64, H/4, W/4]       two residual conv blocks (+ CHM)
    Decoder1   [B, 32, H/2, W/2]       nearest upsample + residual/conv + skip fuse
    Decoder0   [B, 16, H, W]           nearest upsample + residual/conv + skip fuse
    Output     [B, 2, H, W]            linear 1x1 conv

Odd spatial sizes are handled by interpolating each decoder stage to the
actual encoder skip size, so the final output always matches the input H/W.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# Legacy reference constants kept for reporting / backward imports.
ENCODER_CHANNELS = (16, 24, 32, 48)
BOTTLENECK_CHANNELS = 48
DECODER_CHANNELS = (32, 24, 16)
DEFAULT_ENCODER_CHANNELS = (16, 32, 64)


def canonical_normalization(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f'normalization must be a string, got {name!r}')
    key = name.strip().lower().replace('_', '').replace('-', '')
    if key in ('groupnorm', 'gn'):
        return 'groupnorm'
    if key in ('instancenorm', 'in'):
        return 'instancenorm'
    raise ValueError(f"Unsupported normalization {name!r}; expected 'GroupNorm' or 'InstanceNorm'")


def canonical_activation(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f'activation must be a string, got {name!r}')
    key = name.strip().lower().replace('_', '').replace('-', '')
    if key in ('silu', 'swish'):
        return 'silu'
    if key in ('leakyrelu', 'lrelu'):
        return 'leakyrelu'
    raise ValueError(f"Unsupported activation {name!r}; expected 'SiLU' or 'LeakyReLU'")


def _make_norm(channels: int, normalization: str = 'groupnorm') -> nn.Module:
    norm = canonical_normalization(normalization)
    if norm == 'instancenorm':
        return nn.InstanceNorm2d(channels, affine=True)
    for groups in (8, 4, 2, 1):
        if channels % groups == 0 and channels // groups >= 2:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


def _make_activation(activation: str = 'silu') -> nn.Module:
    act = canonical_activation(activation)
    if act == 'leakyrelu':
        return nn.LeakyReLU(negative_slope=0.01, inplace=True)
    return nn.SiLU(inplace=True)


class ResidualConvBlock(nn.Module):
    """Two 3x3 convolutions with normalization, activation and residual skip."""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            normalization: str = 'groupnorm',
            activation: str = 'silu',
    ):
        super().__init__()
        self.normalization = canonical_normalization(normalization)
        self.activation_name = canonical_activation(activation)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = _make_norm(out_channels, self.normalization)
        self.act1 = _make_activation(self.activation_name)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = _make_norm(out_channels, self.normalization)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels else nn.Identity()
        )
        self.act2 = _make_activation(self.activation_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act2(h + self.skip(x))


class DoubleConvResBlock(ResidualConvBlock):
    """Backward-compatible same-channel double-conv residual block."""

    def __init__(self, channels: int, normalization: str = 'groupnorm', activation: str = 'silu'):
        super().__init__(channels, channels, normalization=normalization, activation=activation)


def validate_unet_config(
        encoder_channels,
        num_pool_layers: int,
        input_channels: int,
        output_channels: int,
) -> tuple[tuple[int, ...], int]:
    if isinstance(num_pool_layers, bool) or not isinstance(num_pool_layers, int) or num_pool_layers < 1:
        raise ValueError(f'num_pool_layers must be an integer >= 1, got {num_pool_layers!r}')
    if not isinstance(encoder_channels, (list, tuple)) or len(encoder_channels) == 0:
        raise ValueError(f'encoder_channels must be a non-empty list/tuple, got {encoder_channels!r}')
    channels = []
    for value in encoder_channels:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f'encoder_channels entries must be positive integers, got {encoder_channels!r}')
        channels.append(int(value))
    if len(channels) != num_pool_layers + 1:
        raise ValueError(
            f'len(encoder_channels) must equal num_pool_layers + 1 = {num_pool_layers + 1}, '
            f'got {len(channels)} ({channels})'
        )
    if input_channels <= 0 or output_channels <= 0:
        raise ValueError('input_channels and output_channels must be positive')
    return tuple(channels), int(num_pool_layers)


class UNetEncoder(nn.Module):
    """Shared current-frame encoder producing bottleneck + multi-scale skips."""

    def __init__(
            self,
            input_channels: int = 2,
            encoder_channels=(16, 32, 64),
            num_pool_layers: int = 2,
            normalization: str = 'groupnorm',
            activation: str = 'silu',
    ):
        super().__init__()
        channels, pools = validate_unet_config(encoder_channels, num_pool_layers, input_channels, 1)
        self.input_channels = int(input_channels)
        self.encoder_channels = channels
        self.num_pool_layers = pools
        self.normalization = canonical_normalization(normalization)
        self.activation = canonical_activation(activation)

        self.stem = ResidualConvBlock(
            self.input_channels, channels[0],
            normalization=self.normalization, activation=self.activation,
        )
        self.pools = nn.ModuleList([nn.AvgPool2d(kernel_size=2, stride=2) for _ in range(pools)])
        self.down_blocks = nn.ModuleList([
            ResidualConvBlock(
                channels[level], channels[level + 1],
                normalization=self.normalization, activation=self.activation,
            )
            for level in range(pools)
        ])
        self.bottleneck_blocks = nn.Sequential(
            ResidualConvBlock(
                channels[-1], channels[-1],
                normalization=self.normalization, activation=self.activation,
            ),
            ResidualConvBlock(
                channels[-1], channels[-1],
                normalization=self.normalization, activation=self.activation,
            ),
        )

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4 or x.shape[1] != self.input_channels:
            raise ValueError(
                f'Encoder expects [B,{self.input_channels},H,W], got {tuple(x.shape)}'
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        self._validate_input(x)
        stages: list[torch.Tensor] = [self.stem(x)]
        for pool, block in zip(self.pools, self.down_blocks):
            stages.append(block(pool(stages[-1])))
        bottleneck = self.bottleneck_blocks(stages[-1])
        skips = tuple(stages[:-1])  # shallow -> deep, excludes bottleneck input
        return bottleneck, skips

    def encode_bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        """Bottleneck-only path used for detached FIFO history features."""
        self._validate_input(x)
        h = self.stem(x)
        for pool, block in zip(self.pools, self.down_blocks):
            h = block(pool(h))
        return self.bottleneck_blocks(h)


class UNetDecoder(nn.Module):
    """Per-cascade decoder: fused bottleneck + current-frame skips -> residual."""

    def __init__(
            self,
            encoder_channels=(16, 32, 64),
            num_pool_layers: int = 2,
            output_channels: int = 2,
            normalization: str = 'groupnorm',
            activation: str = 'silu',
    ):
        super().__init__()
        channels, pools = validate_unet_config(encoder_channels, num_pool_layers, 1, output_channels)
        self.encoder_channels = channels
        self.num_pool_layers = pools
        self.output_channels = int(output_channels)
        self.normalization = canonical_normalization(normalization)
        self.activation = canonical_activation(activation)

        self.up_blocks = nn.ModuleList()
        self.fuse_blocks = nn.ModuleList()
        for level in range(pools - 1, -1, -1):
            in_ch = channels[level + 1]
            out_ch = channels[level]
            self.up_blocks.append(ResidualConvBlock(
                in_ch, out_ch, normalization=self.normalization, activation=self.activation,
            ))
            self.fuse_blocks.append(ResidualConvBlock(
                out_ch * 2, out_ch, normalization=self.normalization, activation=self.activation,
            ))
        self.head = nn.Conv2d(channels[0], self.output_channels, kernel_size=1, bias=True)

    def forward(self, bottleneck: torch.Tensor, skips) -> torch.Tensor:
        if len(skips) != self.num_pool_layers:
            raise ValueError(
                f'Expected {self.num_pool_layers} skip tensors, got {len(skips)}'
            )
        up = bottleneck
        idx = 0
        for level in range(self.num_pool_layers - 1, -1, -1):
            skip = skips[level]
            up = F.interpolate(up, size=skip.shape[-2:], mode='nearest')
            up = self.up_blocks[idx](up)
            up = self.fuse_blocks[idx](torch.cat([up, skip], dim=1))
            idx += 1
        return self.head(up)

    @property
    def decoder_channels(self) -> tuple[int, ...]:
        return tuple(self.encoder_channels[level] for level in range(self.num_pool_layers - 1, -1, -1))


# Compatibility aliases used by older imports; prefer UNetEncoder/UNetDecoder.
SingleChannelEncoder = UNetEncoder
SingleChannelDecoder = UNetDecoder
