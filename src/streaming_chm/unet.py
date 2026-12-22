"""Single-channel historyless U-Net encoder and per-cascade amplitude decoder.

The encoder follows README section 4.2 exactly:
  Input  [B, 1, H, W]        current-frame magnitude only (no Stem, no temporal stack)
  Down1  Conv3x3 stride2 1->4, GroupNorm, SiLU   -> skip1 [B, 4, H/2, W/2]
  Down2  Conv3x3 stride2 4->16, GroupNorm, SiLU  -> [B, 16, H/4, W/4]
  Backbone two double-conv residual blocks @ 16  -> bottleneck [B, 16, H/4, W/4]

The decoder mirrors the encoder with two upsampling/fusion stages and a
1x1 linear head that outputs the single-channel magnitude correction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(channels: int) -> nn.GroupNorm:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0 and channels // groups >= 2:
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
    """Historyless encoder: magnitude [B,1,H,W] -> bottleneck [B,16,H/4,W/4] + skips.

    No Stem module is used. Skip features passed to the decoder are the raw
    input magnitude (full resolution, 1 channel) and the Down1 feature
    (half resolution, 4 channels). No history is read here; temporal stacking
    is never performed.
    """

    def __init__(self):
        super().__init__()
        self.down1 = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=3, stride=2, padding=1, bias=False),
            _norm(4),
            nn.SiLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, stride=2, padding=1, bias=False),
            _norm(16),
            nn.SiLU(inplace=True),
        )
        self.backbone = nn.Sequential(
            DoubleConvResBlock(16),
            DoubleConvResBlock(16),
        )

    def forward(self, mag: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if mag.ndim != 4 or mag.shape[1] != 1:
            raise ValueError(f'Encoder expects single-channel magnitude [B,1,H,W], got {tuple(mag.shape)}')
        skip_half = self.down1(mag)       # [B, 4, H/2, W/2]
        out = self.down2(skip_half)       # [B, 16, H/4, W/4]
        bottleneck = self.backbone(out)   # [B, 16, H/4, W/4]
        return bottleneck, (mag, skip_half)


class SingleChannelDecoder(nn.Module):
    """Amplitude decoder: fused bottleneck + skips -> single-channel delta magnitude.

    Up1: upsample bottleneck to H/2, conv 16->4, concat Down1 skip (4), fuse -> 4
    Up2: upsample to H, concat input magnitude skip (1), fuse -> 4
    Head: 1x1 conv 4->1, linear
    """

    def __init__(self):
        super().__init__()
        self.up1_conv = _conv_block(16, 4)
        self.fuse1 = _conv_block(4 + 4, 4)
        self.fuse2 = _conv_block(4 + 1, 4)
        self.head = nn.Conv2d(4, 1, kernel_size=1)

    def forward(self, bottleneck: torch.Tensor, skips: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        mag_skip, half_skip = skips
        up = F.interpolate(bottleneck, size=half_skip.shape[-2:], mode='bilinear', align_corners=False)
        up = self.up1_conv(up)
        fused = self.fuse1(torch.cat([up, half_skip], dim=1))

        up = F.interpolate(fused, size=mag_skip.shape[-2:], mode='bilinear', align_corners=False)
        fused = self.fuse2(torch.cat([up, mag_skip], dim=1))
        return self.head(fused)
