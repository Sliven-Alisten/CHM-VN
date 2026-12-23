"""Historyless single-channel magnitude U-Net and independent per-cascade decoders.

Fixed channel topology from the design specification:
    1 -> 16 (stem) -> 24 (down1) -> 32 (down2) -> 48 (down3)
      -> two 48-channel bottleneck residual blocks
      -> 32 (up1) -> 24 (up2) -> 16 (up3) -> 1 (linear 1x1 head)

The encoder consumes only the current normalized magnitude [B,1,H,W] and is
shared by all cascades.  Decoders are independent per cascade and preserve
the phase through the caller's residual/phase formulation.  The 1x1 output
head is linear; non-negativity is applied after the residual addition.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


ENCODER_CHANNELS = (16, 24, 32, 48)
BOTTLENECK_CHANNELS = 48
DECODER_CHANNELS = (32, 24, 16)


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
    """Two 3x3 conv residual block (GroupNorm + SiLU) at the bottleneck."""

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
    """Historyless encoder: magnitude [B,1,H,W] -> bottleneck [B,48,H/8,W/8].

    Skip features are the full-resolution stem feature (16 ch), the half
    resolution down1 feature (24 ch) and the quarter resolution down2 feature
    (32 ch).  No temporal stacking or history access happens here.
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
        self.down3 = nn.Sequential(
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1, bias=False),
            _norm(48),
            nn.SiLU(inplace=True),
        )
        self.backbone = nn.Sequential(
            DoubleConvResBlock(48),
            DoubleConvResBlock(48),
        )

    def forward(
            self, mag: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if mag.ndim != 4 or mag.shape[1] != 1:
            raise ValueError(f'Encoder expects single-channel magnitude [B,1,H,W], got {tuple(mag.shape)}')
        skip_full = self.stem(mag)            # [B, 16, H, W]
        skip_half = self.down1(skip_full)     # [B, 24, ceil(H/2), ceil(W/2)]
        skip_quarter = self.down2(skip_half)  # [B, 32, ceil(H/4), ceil(W/4)]
        deep = self.down3(skip_quarter)       # [B, 48, ceil(H/8), ceil(W/8)]
        bottleneck = self.backbone(deep)      # [B, 48, ceil(H/8), ceil(W/8)]
        return bottleneck, (skip_full, skip_half, skip_quarter)

    def encode_bottleneck(self, mag: torch.Tensor) -> torch.Tensor:
        """Bottleneck-only encoder path (used for detached FIFO history)."""
        if mag.ndim != 4 or mag.shape[1] != 1:
            raise ValueError(f'Encoder expects single-channel magnitude [B,1,H,W], got {tuple(mag.shape)}')
        x = self.stem(mag)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        return self.backbone(x)


class SingleChannelDecoder(nn.Module):
    """Amplitude decoder for one cascade: fused bottleneck + skips -> delta magnitude.

    Up1: upsample to quarter resolution, conv 48->32, fuse down2 skip (32) -> 32
    Up2: upsample to half resolution, conv 32->24, fuse down1 skip (24) -> 24
    Up3: upsample to full resolution, conv 24->16, fuse stem skip (16) -> 16
    Head: linear 1x1 conv 16->1 (no non-negative activation)
    """

    def __init__(self):
        super().__init__()
        self.up1_conv = _conv_block(48, 32)
        self.fuse1 = _conv_block(32 + 32, 32)
        self.up2_conv = _conv_block(32, 24)
        self.fuse2 = _conv_block(24 + 24, 24)
        self.up3_conv = _conv_block(24, 16)
        self.fuse3 = _conv_block(16 + 16, 16)
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(
            self,
            bottleneck: torch.Tensor,
            skips: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        full_skip, half_skip, quarter_skip = skips
        up = F.interpolate(
            bottleneck, size=quarter_skip.shape[-2:], mode='bilinear', align_corners=False,
        )
        up = self.up1_conv(up)
        fused = self.fuse1(torch.cat([up, quarter_skip], dim=1))

        up = F.interpolate(
            fused, size=half_skip.shape[-2:], mode='bilinear', align_corners=False,
        )
        up = self.up2_conv(up)
        fused = self.fuse2(torch.cat([up, half_skip], dim=1))

        up = F.interpolate(
            fused, size=full_skip.shape[-2:], mode='bilinear', align_corners=False,
        )
        up = self.up3_conv(up)
        fused = self.fuse3(torch.cat([up, full_skip], dim=1))
        return self.head(fused)
