"""Lightweight bottleneck Causal History Model (CHM).

Implements the streamlined bottleneck CHM:
  * Local State Align: non-overlapping patch tokens, each query patch checks
    only a local `search_window x search_window` candidate grid in each
    history frame, masks out-of-bounds/invalid candidates, keeps Top-k and
    gathers only local values (never an N x N attention matrix in forward).
    Bottleneck spatial maps are right/bottom zero-padded to a multiple of
    `patch_size` for tokenisation, with partial boundary patches retained by a
    per-pixel valid mask; similarity uses only jointly valid dimensions and
    value aggregation normalizes by valid contribution. Output is cropped back
    to the original bottleneck size.
  * Temporal Router: attention only over history frames at the same patch
    position, with per-frame bias and invalid-history masking.
  * Confidence Gate: single-channel spatial gate combining [F, U, |F-U|],
    residual F + alpha_k * g * U with per-cascade learnable alpha initialized
    to `gate_alpha_init` (default 0.01).

No valid history (empty list or all masks False, per sample) is an exact
identity bypass.  Debug attention is only returned when explicitly requested.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _validate_common(dim: int, patch_size: int, search_window: int, topk: int, history_length: int) -> None:
    if dim <= 0:
        raise ValueError(f'dim must be positive, got {dim}')
    if patch_size <= 0:
        raise ValueError(f'patch_size must be positive, got {patch_size}')
    if search_window <= 0 or search_window % 2 == 0:
        raise ValueError(f'search_window must be a positive odd integer, got {search_window}')
    if topk <= 0 or topk > search_window ** 2:
        raise ValueError(f'topk must be in [1, search_window^2={search_window ** 2}], got {topk}')
    if history_length <= 0:
        raise ValueError(f'history_length must be positive for CHM, got {history_length}')


def _pad_and_patch(x: torch.Tensor, patch_size: int):
    """Right/bottom zero-pad to a patch multiple and patchify.

    Args:
        x: [B, C, H, W] real feature map.

    Returns:
        tokens: [B, N, C, P] with N = hp*wp, P = patch_size^2.
        patch_valid: BoolTensor [N, P] True at original (non-padding) pixels.
        grid: (hp, wp).
    """
    if x.ndim != 4:
        raise ValueError(f'Expected feature map [B,C,H,W], got {tuple(x.shape)}')
    b, c, h, w = x.shape
    p = int(patch_size)
    hp = (h + p - 1) // p
    wp = (w + p - 1) // p
    hpix, wpix = hp * p, wp * p
    x_pad = F.pad(x, (0, wpix - w, 0, hpix - h), mode='constant', value=0.0)
    # [B, C, hp, p, wp, p] -> [B, hp, wp, C, p, p]
    tokens = x_pad.view(b, c, hp, p, wp, p).permute(0, 2, 4, 1, 3, 5).contiguous()
    tokens = tokens.view(b, hp * wp, c, p * p)
    valid = torch.zeros((hpix, wpix), dtype=torch.bool, device=x.device)
    valid[:h, :w] = True
    patch_valid = valid.view(hp, p, wp, p).permute(0, 2, 1, 3).contiguous().view(hp * wp, p * p)
    return tokens, patch_valid, (hp, wp)


def _unpatchify_crop(
        tokens: torch.Tensor,
        patch_size: int,
        channels: int,
        hp: int,
        wp: int,
        h: int,
        w: int,
) -> torch.Tensor:
    """[B, N, C, P] -> [B, C, H, W], cropping only the padding back off."""
    b, n, c, pp = tokens.shape
    p = int(patch_size)
    if n != hp * wp or c != channels or pp != p * p:
        raise ValueError('Token shape is inconsistent with target patch grid/channels')
    x = tokens.view(b, hp, wp, c, p, p).permute(0, 3, 1, 4, 2, 5).contiguous()
    x = x.view(b, c, hp * p, wp * p)
    return x[..., :h, :w]


def _local_candidate_index(
        hp: int, wp: int, search_window: int, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local candidate patch indices [N, W^2] and in-bounds validity [N, W^2]."""
    radius = search_window // 2
    ys, xs = torch.meshgrid(
        torch.arange(hp, device=device), torch.arange(wp, device=device), indexing='ij',
    )
    ys = ys.reshape(-1)
    xs = xs.reshape(-1)
    offsets = torch.arange(-radius, radius + 1, device=device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
    cand_y = ys[:, None] + dy.reshape(1, -1)
    cand_x = xs[:, None] + dx.reshape(1, -1)
    valid = (cand_y >= 0) & (cand_y < hp) & (cand_x >= 0) & (cand_x < wp)
    safe_y = cand_y.clamp(0, hp - 1)
    safe_x = cand_x.clamp(0, wp - 1)
    idx = safe_y * wp + safe_x
    return idx, valid


def _safe_softmax(scores: torch.Tensor, valid: torch.Tensor, dim: int) -> torch.Tensor:
    """Softmax over `dim` ignoring invalid entries; all-invalid rows become 0."""
    valid_bool = valid.to(dtype=torch.bool)
    safe = torch.where(valid_bool, scores, torch.zeros_like(scores))
    max_val = safe.amax(dim=dim, keepdim=True)
    exp = torch.exp(safe - max_val) * valid_bool.to(scores.dtype)
    denom = exp.sum(dim=dim, keepdim=True)
    return torch.where(denom > 0, exp / denom.clamp_min(1e-12), torch.zeros_like(exp))


def _normalize_history_valid(
        history_valid, batch: int, num_history: int, device: torch.device,
) -> list[torch.Tensor]:
    if history_valid is None:
        return [torch.ones(batch, dtype=torch.bool, device=device) for _ in range(num_history)]
    if torch.is_tensor(history_valid):
        if history_valid.ndim == 2 and history_valid.shape == (batch, num_history):
            return [history_valid[:, i].to(device=device, dtype=torch.bool) for i in range(num_history)]
        if history_valid.ndim == 1 and history_valid.shape[0] == batch and num_history == 1:
            return [history_valid.to(device=device, dtype=torch.bool)]
        raise ValueError(
            f'history_valid tensor must be [B={batch}, L={num_history}], got {tuple(history_valid.shape)}'
        )
    if isinstance(history_valid, (list, tuple)):
        if len(history_valid) != num_history:
            raise ValueError(f'history_valid length {len(history_valid)} != history length {num_history}')
        out: list[torch.Tensor] = []
        for i, entry in enumerate(history_valid):
            t = torch.as_tensor(entry, device=device)
            if t.ndim == 0:
                t = t.view(1).expand(batch)
            if t.shape != (batch,):
                raise ValueError(f'history_valid[{i}] must have shape [B={batch}], got {tuple(t.shape)}')
            out.append(t.to(dtype=torch.bool))
        return out
    raise TypeError('history_valid must be None, a [B,L] tensor, or a list/tuple of [B] tensors')


class LocalStateAlign(nn.Module):
    """Local patch-state alignment from current feature to each history frame."""

    def __init__(
            self,
            dim: int,
            patch_size: int = 3,
            search_window: int = 5,
            topk: int = 3,
            bias: bool = True,
    ):
        super().__init__()
        _validate_common(dim, patch_size, search_window, topk, 1)
        self.dim = dim
        self.patch_size = patch_size
        self.search_window = search_window
        self.topk = topk
        self.radius = search_window // 2
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.k_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.v_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(
            self,
            current: torch.Tensor,
            history: list[torch.Tensor],
            history_valid: list[torch.Tensor] | None = None,
            return_info: bool = False,
    ):
        if len(history) == 0:
            return ([], {}) if return_info else []
        if current.ndim != 4:
            raise ValueError(f'Expected current [B,C,H,W], got {tuple(current.shape)}')
        b, c, h, w = current.shape
        if c != self.dim:
            raise ValueError(f'Expected {self.dim} channels, got {c}')
        p = self.patch_size
        valid_masks = _normalize_history_valid(history_valid, b, len(history), current.device)

        q_tok, q_patch_valid, (hp, wp) = _pad_and_patch(self.q_proj(current), p)
        n_patches = hp * wp
        cand_idx, cand_grid_ok = _local_candidate_index(hp, wp, self.search_window, current.device)
        window_candidates = cand_idx.shape[1]
        k_eff = min(self.topk, window_candidates)

        # Candidate patch valid masks and query/candidate intersection masks.
        cand_patch_valid = q_patch_valid[cand_idx]  # [N, W2, P]
        both_valid = q_patch_valid[:, None, :] & cand_patch_valid  # [N, W2, P]
        valid_counts = both_valid.sum(dim=-1)  # [N, W2]
        cand_ok = cand_grid_ok & (valid_counts > 0)  # [N, W2]
        both_float = both_valid.to(dtype=q_tok.dtype).view(1, n_patches, window_candidates, p * p)
        d_eff = (c * valid_counts.clamp_min(1)).to(dtype=q_tok.dtype).sqrt().view(1, n_patches, window_candidates)
        cand_idx_flat = cand_idx.reshape(-1)

        aligned_list: list[torch.Tensor] = []
        info: dict | None = None
        if return_info:
            info = {
                'topk_indices': [],
                'topk_weights': [],
                'local_sim': [],
                'candidate_ok': cand_ok,
                'patch_valid': q_patch_valid,
                'grid': (hp, wp),
                'num_candidates': window_candidates,
                'topk_effective': k_eff,
            }

        for i, h_feat in enumerate(history):
            if h_feat.shape != current.shape:
                raise ValueError(
                    f'History feature shape {tuple(h_feat.shape)} does not match current {tuple(current.shape)}'
                )
            k_tok, k_patch_valid, k_grid = _pad_and_patch(self.k_proj(h_feat), p)
            v_tok, _, v_grid = _pad_and_patch(self.v_proj(h_feat), p)
            if k_grid != (hp, wp) or v_grid != (hp, wp) or k_patch_valid.shape != q_patch_valid.shape:
                raise ValueError('History feature patch grid does not match current feature grid')

            # Gather only local candidate K patches: [B, N, W2, C, P].
            k_cand = k_tok[:, cand_idx_flat, :, :].reshape(b, n_patches, window_candidates, c, p * p)
            prod = q_tok.unsqueeze(2) * k_cand  # [B, N, W2, C, P]
            sum_c = prod.sum(dim=3)  # [B, N, W2, P]
            sim = (sum_c * both_float).sum(dim=-1) / d_eff  # [B, N, W2]

            frame_valid = valid_masks[i].view(b, 1, 1)
            sim_valid = cand_ok.view(1, n_patches, window_candidates) & frame_valid
            sim = sim.masked_fill(~sim_valid, float('-inf'))

            top_scores, top_slot = torch.topk(sim, k=k_eff, dim=-1)  # [B, N, k_eff]
            slot_valid = torch.isfinite(top_scores)
            weights = _safe_softmax(
                torch.where(slot_valid, top_scores, torch.zeros_like(top_scores)), slot_valid, dim=-1,
            )

            top_patch_idx = (
                cand_idx.view(1, n_patches, window_candidates)
                .expand(b, n_patches, window_candidates)
                .gather(-1, top_slot)
            )  # [B, N, k_eff]

            # Gather selected V patches directly from history tokens.
            v_flat = v_tok.reshape(b, n_patches, c * p * p)
            batch_index = torch.arange(b, device=current.device).view(b, 1, 1)
            top_v = v_flat[batch_index, top_patch_idx].reshape(b, n_patches, k_eff, c, p * p)

            # V padding is zero; normalize aggregation by valid contribution
            # at each local pixel so boundary zero-padding never dilutes values.
            sel_patch_valid = q_patch_valid[top_patch_idx]  # [B, N, k_eff, P]
            q_mask = q_patch_valid.view(1, n_patches, 1, p * p)
            sel_ok = sel_patch_valid & q_mask
            w_eff = weights.unsqueeze(-1) * sel_ok.to(dtype=weights.dtype)  # [B, N, k_eff, P]
            denom = w_eff.sum(dim=2)  # [B, N, P]
            num = (w_eff.unsqueeze(3) * top_v).sum(dim=2)  # [B, N, C, P]
            aligned_tok = torch.where(
                denom.unsqueeze(2) > 0,
                num / denom.unsqueeze(2).clamp_min(1e-12),
                torch.zeros_like(num),
            )
            aligned_map = _unpatchify_crop(aligned_tok, p, c, hp, wp, h, w)
            aligned_list.append(aligned_map)

            if return_info:
                info['topk_indices'].append(top_patch_idx)
                info['topk_weights'].append(weights)
                info['local_sim'].append(sim)

        if return_info:
            return aligned_list, info
        return aligned_list


class TemporalRouter(nn.Module):
    """Route history frames only at the same patch position (no spatial attention)."""

    def __init__(
            self,
            dim: int,
            patch_size: int = 3,
            history_length: int = 2,
            bias: bool = True,
    ):
        super().__init__()
        if dim <= 0 or patch_size <= 0 or history_length <= 0:
            raise ValueError('TemporalRouter dim/patch_size/history_length must be positive')
        self.dim = dim
        self.patch_size = patch_size
        self.history_length = history_length
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.k_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.v_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.frame_bias = nn.Parameter(torch.zeros(history_length))

    def forward(
            self,
            current: torch.Tensor,
            aligned_history: list[torch.Tensor],
            history_valid: list[torch.Tensor] | None = None,
            return_info: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        if len(aligned_history) == 0:
            return (current, {}) if return_info else current
        if current.ndim != 4:
            raise ValueError(f'Expected current [B,C,H,W], got {tuple(current.shape)}')
        b, c, h, w = current.shape
        if c != self.dim:
            raise ValueError(f'Expected {self.dim} channels, got {c}')
        p = self.patch_size
        masks = _normalize_history_valid(history_valid, b, len(aligned_history), current.device)

        q_tok, q_valid, (hp, wp) = _pad_and_patch(self.q_proj(current), p)
        n_patches = hp * wp
        offset = max(0, self.history_length - len(aligned_history))

        scores_list: list[torch.Tensor] = []
        masks_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        for i, aligned in enumerate(aligned_history):
            if aligned.shape != current.shape:
                raise ValueError(
                    f'Aligned history shape {tuple(aligned.shape)} does not match current {tuple(current.shape)}'
                )
            k_tok, k_valid, k_grid = _pad_and_patch(self.k_proj(aligned), p)
            v_tok, v_valid, v_grid = _pad_and_patch(self.v_proj(aligned), p)
            if k_grid != (hp, wp) or v_grid != (hp, wp) or k_valid.shape != q_valid.shape:
                raise ValueError('Aligned history patch grid does not match current feature grid')
            both = q_valid & k_valid  # [N, P]
            both_mask = both.to(dtype=q_tok.dtype).view(1, n_patches, 1, p * p)
            dot = ((q_tok * k_tok) * both_mask).sum(dim=2).sum(dim=-1)  # [B, N]
            counts = both.sum(dim=-1).clamp_min(1).to(dtype=q_tok.dtype)
            d_eff = (c * counts).sqrt().view(1, n_patches)
            slot = min(offset + i, self.history_length - 1)
            score = dot / d_eff + self.frame_bias[slot]
            fv = masks[i].view(b, 1)
            score = score.masked_fill(~fv, float('-inf'))
            scores_list.append(score)
            masks_list.append(fv)
            v_list.append(v_tok)

        scores = torch.stack(scores_list, dim=-1)  # [B, N, L]
        frame_valid = torch.stack([m.squeeze(1) for m in masks_list], dim=-1).view(b, 1, len(aligned_history))
        attn = _safe_softmax(torch.where(frame_valid, scores, torch.zeros_like(scores)), frame_valid, dim=-1)
        v_stack = torch.stack(v_list, dim=2)  # [B, N, L, C, P]
        g_tok = (attn.view(b, n_patches, len(aligned_history), 1, 1) * v_stack).sum(dim=2)
        g_map = _unpatchify_crop(g_tok, p, c, hp, wp, h, w)
        if return_info:
            info = {
                'attn': attn,
                'scores': scores,
                'grid': (hp, wp),
                'slots': [min(offset + i, self.history_length - 1) for i in range(len(aligned_history))],
            }
            return g_map, info
        return g_map


class CausalHistoryModel(nn.Module):
    """Bottleneck CHM: history projection + local align + temporal router + gate."""

    def __init__(
            self,
            dim: int,
            patch_size: int = 3,
            search_window: int = 5,
            topk: int = 3,
            history_length: int = 2,
            bias: bool = True,
            use_local_align: bool = True,
            use_temporal_router: bool = True,
            use_gate: bool = True,
            gate_alpha_init: float = 0.01,
    ):
        super().__init__()
        _validate_common(dim, patch_size, search_window, topk, history_length)
        if not math.isfinite(float(gate_alpha_init)) or float(gate_alpha_init) < 0:
            raise ValueError(f'gate_alpha_init must be finite and >= 0, got {gate_alpha_init}')
        self.dim = dim
        self.patch_size = patch_size
        self.search_window = search_window
        self.topk = topk
        self.history_length = history_length
        self.use_local_align = bool(use_local_align)
        self.use_temporal_router = bool(use_temporal_router)
        self.use_gate = bool(use_gate)

        self.history_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)  # P_k
        self.state_align = LocalStateAlign(
            dim=dim, patch_size=patch_size, search_window=search_window, topk=topk, bias=bias,
        ) if self.use_local_align else None
        self.router = TemporalRouter(
            dim=dim, patch_size=patch_size, history_length=history_length, bias=bias,
        ) if self.use_temporal_router else None
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)  # W_O
        # Confidence Gate: [F, U, |F-U|] -> C -> 1 channel sigmoid gate
        self.gate_conv = nn.Conv2d(3 * dim, dim, kernel_size=1, bias=bias)
        self.gate_act = nn.SiLU()
        self.gate_out = nn.Conv2d(dim, 1, kernel_size=1, bias=bias)
        self.alpha = nn.Parameter(torch.tensor(float(gate_alpha_init), dtype=torch.float32))

    def forward(
            self,
            current: torch.Tensor,
            history: list[torch.Tensor] | None,
            history_valid: list[torch.Tensor] | torch.Tensor | None = None,
            return_attn: bool = False,
            return_stats: bool = False,
    ):
        """Fuse valid past bottleneck features into the current feature.

        Empty history or all-invalid history returns `current` exactly.
        When `return_stats=True` (and `return_attn=False`), returns `(out, stats)`
        with detached `gate` (`None` on bypass) and `alpha`, without collecting
        attention matrices.
        """
        if current.ndim != 4 or current.shape[1] != self.dim:
            raise ValueError(f'CHM expects [B,{self.dim},H,W], got {tuple(current.shape)}')
        b = current.shape[0]
        if history is None or len(history) == 0:
            if return_stats and not return_attn:
                return current, {'gate': None, 'alpha': self.alpha.detach()}
            return (current, {}) if return_attn else current
        if len(history) > self.history_length:
            raise ValueError(
                f'Received {len(history)} history frames but history_length={self.history_length}'
            )
        for h_feat in history:
            if h_feat.shape != current.shape:
                raise ValueError(
                    f'History feature shape {tuple(h_feat.shape)} does not match current {tuple(current.shape)}'
                )
        masks = _normalize_history_valid(history_valid, b, len(history), current.device)
        any_valid = torch.stack(masks, dim=0).any(dim=0)  # [B]
        if not bool(any_valid.any()):
            if return_stats and not return_attn:
                return current, {'gate': None, 'alpha': self.alpha.detach()}
            return (current, {}) if return_attn else current

        projected = [self.history_proj(h) for h in history]

        align_info: dict = {}
        if self.state_align is not None:
            if return_attn:
                aligned, align_info = self.state_align(
                    current, projected, masks, return_info=True,
                )
            else:
                aligned = self.state_align(current, projected, masks, return_info=False)
        else:
            aligned = projected

        router_info: dict = {}
        if self.router is not None:
            if return_attn:
                g, router_info = self.router(current, aligned, masks, return_info=True)
            else:
                g = self.router(current, aligned, masks)
        else:
            # Ablation: masked mean over valid history frames.
            stack = torch.stack(aligned, dim=0)  # [L, B, C, H, W]
            weights = torch.stack(masks, dim=0).to(dtype=stack.dtype).view(len(masks), b, 1, 1, 1)
            g = (stack * weights).sum(dim=0) / weights.sum(dim=0).clamp_min(1.0)

        u = self.out_proj(g)
        if self.use_gate:
            gate_in = torch.cat([current, u, (current - u).abs()], dim=1)
            gate = torch.sigmoid(self.gate_out(self.gate_act(self.gate_conv(gate_in))))
        else:
            gate = torch.ones((b, 1, current.shape[-2], current.shape[-1]),
                              dtype=current.dtype, device=current.device)
        out = current + self.alpha * gate * u
        valid_b = any_valid.view(b, 1, 1, 1)
        out = torch.where(valid_b, out, current)
        if return_attn:
            info = {
                'align': align_info,
                'router': router_info,
                'gate': gate,
                'alpha': self.alpha.detach(),
                'any_valid': any_valid,
            }
            return out, info
        if return_stats:
            return out, {'gate': gate.detach(), 'alpha': self.alpha.detach()}
        return out
