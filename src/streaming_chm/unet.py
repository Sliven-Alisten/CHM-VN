"""Single-channel historyless U-Net encoder and per-cascade amplitude decoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(channels: int) -> nn.GroupNorm:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        _norm(out_ch),
        nn.SiLU(inplace=True),
    )


class DoubleConvResBlock(nn.Module):
    """Two 3x3 conv residual block (GroupNorm + SiLU), used at the bottleneck."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = _norm(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = _norm(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.act(self.norm1(self.conv1(x))))
        out = self.act(self.norm2(out) + x)
        return out


class SingleChannelEncoder(nn.Module):
    """Historyless encoder: magnitude [B,1,H,W] -> bottleneck [B,32,H/4,W/4] + skips.

    Layout follows README section 4.4:
      Stem  Conv3x3 1->16 (skip1)            [B,16,H,W]
      Down1 Conv3x3 stride2 16->24 (skip2)   [B,24,H/2,W/2]
      Down2 Conv3x3 stride2 24->32           [B,32,H/4,W/4]
      Backbone two double-conv residual blocks at 32 channels
    No history is read here; temporal stacking is never performed.
    """

    def __init__(self):
        super().__init__()
        self.stem = _conv_block(1, 16)
        self.down1 = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1, bias=False),
            _norm(24),
            nn.SiLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1, bias=False),
            _norm(32),
            nn.SiLU(inplace=True),
        )
        self.backbone = nn.Sequential(
            DoubleConvResBlock(32),
            DoubleConvResBlock(32),
        )

    def forward(self, mag: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if mag.ndim != 4 or mag.shape[1] != 1:
            raise ValueError(f'Encoder expects single-channel magnitude [B,1,H,W], got {tuple(mag.shape)}')
        skip1 = self.stem(mag)
        skip2 = self.down1(skip1)
        out = self.down2(skip2)
        bottleneck = self.backbone(out)
        return bottleneck, (skip1, skip2)


class SingleChannelDecoder(nn.Module):
    """Amplitude decoder: fused bottleneck + skips -> single-channel delta magnitude."""

    def __init__(self):
        super().__init__()
        # Up1: upsample 32->24, concat skip2 (24), conv fusion -> 24
        self.up1_conv = _conv_block(32, 24)
        self.fuse1 = _conv_block(24 + 24, 24)
        # Up2: upsample 24->16, concat skip1 (16), conv fusion -> 16
        self.up2_conv = _conv_block(24, 16)
        self.fuse2 = _conv_block(16 + 16, 16)
        # Head: 1x1 conv 16->1, linear
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, bottleneck: torch.Tensor, skips: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        skip1, skip2 = skips
        up = F.interpolate(bottleneck, size=skip2.shape[-2:], mode='bilinear', align_corners=False)
        up = self.up1_conv(up)
        fused = self.fuse1(torch.cat([up, skip2], dim=1))

        up = F.interpolate(fused, size=skip1.shape[-2:], mode='bilinear', align_corners=False)
        up = self.up2_conv(up)
        fused = self.fuse2(torch.cat([up, skip1], dim=1))
        return self.head(fused)
