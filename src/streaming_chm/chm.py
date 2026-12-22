"""Lightweight bottleneck Causal History Model (CHM).

Structural ideas (State Align + Frame History Router) are adapted from the
official TURTLE implementation:
  https://github.com/Ascend-Research/Turtle/blob/main/basicsr/models/archs/turtle_arch.py
The differences required by this project are:
  * only the local `search_window x search_window` patch neighbourhood is
    considered (instead of a global/local-L1 mask),
  * Top-k is applied per query patch within each history frame with invalid
    candidates masked before softmax,
  * aligned patches are reconstructed per history frame and fused by a
    patch-token Frame History Router,
  * one CHM is instantiated per Cascade so parameters are never shared.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _validate_common(dim: int, patch_size: int, search_window: int, topk: int, num_heads: int) -> None:
    if dim <= 0 or num_heads <= 0 or dim % num_heads != 0:
        raise ValueError(f'dim={dim} must be divisible by num_heads={num_heads}')
    if patch_size <= 0:
        raise ValueError(f'patch_size must be positive, got {patch_size}')
    if search_window <= 0 or search_window % 2 == 0:
        raise ValueError(f'search_window must be a positive odd integer, got {search_window}')
    if topk <= 0 or topk > search_window ** 2:
        raise ValueError(f'topk must be in [1, search_window^2={search_window ** 2}], got {topk}')


def _patchify(x: torch.Tensor, patch_size: int, num_heads: int) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """[B, C, H, W] -> [B, heads, N, head_dim * p * p]."""
    b, c, h, w = x.shape
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(
            f'Bottleneck spatial size ({h}, {w}) is not divisible by patch_size={patch_size}; '
            'please adjust patch_size or the input size so no feature region is silently dropped.'
        )
    hp, wp = h // patch_size, w // patch_size
    head_dim = c // num_heads
    tokens = x.reshape(b, num_heads, head_dim, hp, patch_size, wp, patch_size)
    tokens = tokens.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
    tokens = tokens.reshape(b, num_heads, hp * wp, head_dim * patch_size * patch_size)
    return tokens, (hp, wp, head_dim)


def _unpatchify(tokens: torch.Tensor, patch_size: int, channels: int, hp: int, wp: int) -> torch.Tensor:
    """[B, heads, N, head_dim * p * p] -> [B, C, H, W]."""
    b, heads, n, token_dim = tokens.shape
    head_dim = token_dim // (patch_size * patch_size)
    if heads * head_dim != channels or n != hp * wp:
        raise ValueError('Token shape is inconsistent with target feature map shape')
    x = tokens.reshape(b, heads, hp, wp, head_dim, patch_size, patch_size)
    x = x.permute(0, 1, 4, 2, 5, 3, 6).contiguous()
    return x.reshape(b, channels, hp * patch_size, wp * patch_size)


class LocalStateAlign(nn.Module):
    """Local patch alignment between current and past bottleneck features."""

    def __init__(
            self,
            dim: int,
            patch_size: int = 8,
            search_window: int = 5,
            topk: int = 5,
            num_heads: int = 4,
            bias: bool = True,
    ):
        super().__init__()
        _validate_common(dim, patch_size, search_window, topk, num_heads)
        self.dim = dim
        self.patch_size = patch_size
        self.search_window = search_window
        self.topk = topk
        self.num_heads = num_heads
        self.radius = search_window // 2

        # Independent 1x1 Q/K/V projections (TURTLE SAB style, without global mask)
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.k_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.v_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def local_window_mask(self, hp: int, wp: int, device: torch.device) -> torch.Tensor:
        """Boolean [N, N] mask: True iff |da| <= radius and |db| <= radius."""
        ys, xs = torch.meshgrid(
            torch.arange(hp, device=device), torch.arange(wp, device=device), indexing='ij',
        )
        coords = torch.stack([ys, xs], dim=-1).reshape(-1, 2)
        diff = (coords[:, None, :] - coords[None, :, :]).abs()
        return (diff[..., 0] <= self.radius) & (diff[..., 1] <= self.radius)

    def forward(
            self,
            current: torch.Tensor,
            history: list[torch.Tensor],
            return_attn: bool = False,
    ):
        if len(history) == 0:
            if return_attn:
                return [], {}
            return []

        if current.ndim != 4:
            raise ValueError(f'Expected bottleneck [B, C, H, W], got {tuple(current.shape)}')
        b, c, h, w = current.shape
        if c != self.dim:
            raise ValueError(f'Expected {self.dim} channels, got {c}')

        p = self.patch_size
        q_map = self.q_proj(current)
        q_tok, (hp, wp, _) = _patchify(q_map, p, self.num_heads)
        num_patches = hp * wp

        window_mask = self.local_window_mask(hp, wp, current.device)  # [N, N]
        window_mask = window_mask.view(1, 1, num_patches, num_patches)
        k_eff = min(self.topk, num_patches)
        scale = math.sqrt(q_tok.shape[-1])

        aligned: list[torch.Tensor] = []
        attn_weights: list[torch.Tensor] = []
        topk_indices: list[torch.Tensor] = []
        for h_feat in history:
            if h_feat.shape != current.shape:
                raise ValueError(
                    f'History feature shape {tuple(h_feat.shape)} does not match current {tuple(current.shape)}'
                )
            k_tok, meta = _patchify(self.k_proj(h_feat), p, self.num_heads)
            v_tok, _ = _patchify(self.v_proj(h_feat), p, self.num_heads)
            if meta != (hp, wp, q_tok.shape[-1] // (p * p)):
                raise ValueError('History feature patch grid does not match current feature grid')

            # Scaled dot-product similarity, restricted to the local window.
            sim = torch.matmul(q_tok, k_tok.transpose(-2, -1)) / scale  # [B, heads, N, N]
            sim = sim.masked_fill(~window_mask, float('-inf'))

            top_scores, top_idx = torch.topk(sim, k=k_eff, dim=-1)  # [B, heads, N, k_eff]
            weights = torch.softmax(top_scores, dim=-1)
            # Invalid candidates were assigned -inf, so their softmax weight is exactly 0.
            full_weights = torch.zeros_like(sim).scatter(-1, top_idx, weights)
            aligned_tok = torch.matmul(full_weights, v_tok)  # [B, heads, N, D]
            aligned_map = _unpatchify(aligned_tok, p, c, hp, wp)
            aligned.append(aligned_map)

            if return_attn:
                attn_weights.append(full_weights)
                topk_indices.append(top_idx)

        if return_attn:
            attn_info = {
                'weights': attn_weights,
                'topk_indices': topk_indices,
                'window_mask': window_mask,
                'num_patches': num_patches,
                'grid': (hp, wp),
            }
            return aligned, attn_info
        return aligned


class FrameHistoryRouter(nn.Module):
    """Lightweight patch-token Frame History Router (TURTLE FHR adaptation).

    Queries come from the current bottleneck feature. Keys and values come from
    the aligned history features. Each history patch token is attended globally
    across the aligned history tokens of all valid history frames, which keeps
    the cost small (N=112 patches vs. H*W=7168 pixels at the bottleneck).
    """

    def __init__(
            self,
            dim: int,
            patch_size: int = 8,
            num_heads: int = 4,
            bias: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=bias)
        self.kv_proj = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2, bias=bias)

    def forward(self, current: torch.Tensor, aligned_history: list[torch.Tensor]) -> torch.Tensor:
        b, c, h, w = current.shape
        p = self.patch_size

        q_map = self.q_dwconv(self.q_proj(current))
        q_tok, (hp, wp, head_dim) = _patchify(q_map, p, self.num_heads)  # [B, heads, N, D]

        k_list = []
        v_list = []
        for aligned in aligned_history:
            kv_map = self.kv_dwconv(self.kv_proj(aligned))
            k_map, v_map = kv_map.chunk(2, dim=1)
            k_tok, _ = _patchify(k_map, p, self.num_heads)
            v_tok, _ = _patchify(v_map, p, self.num_heads)
            k_list.append(k_tok)
            v_list.append(v_tok)

        # TURTLE FHR: normalised queries/keys, learnable per-head temperature,
        # softmax over all history tokens (frames x patches).
        q_tok = F.normalize(q_tok, dim=-1, eps=1e-6)
        k_all = F.normalize(torch.cat(k_list, dim=2), dim=-1, eps=1e-6)  # [B, heads, L*N, D]
        v_all = torch.cat(v_list, dim=2)

        attn = torch.matmul(q_tok, k_all.transpose(-2, -1)) * self.temperature.view(1, self.num_heads, 1, 1)
        attn = torch.softmax(attn, dim=-1)
        g_tok = torch.matmul(attn, v_all)  # [B, heads, N, D]
        return _unpatchify(g_tok, p, c, hp, wp)


class CausalHistoryModel(nn.Module):
    """Bottleneck CHM: local Top-k State Align + Frame History Router + residual."""

    def __init__(
            self,
            dim: int,
            patch_size: int = 8,
            search_window: int = 5,
            topk: int = 5,
            history_length: int = 2,
            num_heads: int = 4,
            bias: bool = True,
            use_state_align: bool = True,
            use_fhr: bool = True,
    ):
        super().__init__()
        _validate_common(dim, patch_size, search_window, topk, num_heads)
        if history_length <= 0:
            raise ValueError(f'history_length must be positive for CHM, got {history_length}')
        self.dim = dim
        self.patch_size = patch_size
        self.search_window = search_window
        self.topk = topk
        self.history_length = history_length
        self.use_state_align = use_state_align
        self.use_fhr = use_fhr

        self.state_align = LocalStateAlign(
            dim=dim, patch_size=patch_size, search_window=search_window, topk=topk, num_heads=num_heads, bias=bias,
        ) if use_state_align else None
        self.router = FrameHistoryRouter(
            dim=dim, patch_size=patch_size, num_heads=num_heads, bias=bias,
        ) if use_fhr else None
        # W_O in F~ = F + W_O * G
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(
            self,
            current: torch.Tensor,
            history: list[torch.Tensor],
            return_attn: bool = False,
    ):
        """Fuse past features into the current bottleneck.

        Empty history -> identity bypass (first frame / disabled history).
        """
        if history is None or len(history) == 0:
            if return_attn:
                return current, {}
            return current
        if len(history) > self.history_length:
            raise ValueError(
                f'Received {len(history)} history frames but history_length={self.history_length}'
            )

        attn_info = {}
        if self.use_state_align and self.state_align is not None:
            aligned, attn_info = self.state_align(current, history, return_attn=True)
        else:
            aligned = list(history)

        if self.use_fhr and self.router is not None:
            g = self.router(current, aligned)
        else:
            g = torch.stack(aligned, dim=0).mean(dim=0)

        out = current + self.out_proj(g)
        if return_attn:
            return out, attn_info
        return out
