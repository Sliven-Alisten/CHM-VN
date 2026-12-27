"""Bottleneck Causal History Model (CHM) with adaptive history selection.

Components:
  * Local State Align: non-overlapping patch tokens, local
    ``search_window x search_window`` candidate search per history frame,
    similarity in {scaled_dot_product, cosine}, candidate selection in
    {fixed_topk, adaptive_threshold}, masked-softmax aggregation with padding
    aware valid-contribution normalization and optional query-patch chunking.
  * Temporal Router: attention only over history frames at the same patch
    position; spatial match success masks are honoured so unmatched history
    frames cannot enter the temporal softmax.
  * Explicit match confidence: per history/query-patch
    ``sigmoid((best_similarity - similarity_threshold) / confidence_temperature)``
    (zero without a valid selected candidate), aggregated with temporal router
    weights and restored to bottleneck spatial resolution.
  * Confidence Gate: ``F_out = F + alpha_k * confidence * g * U`` with
    ``g = sigmoid(Conv1x1(SiLU(Conv1x1([F,U,|F-U|]))))``.

All-invalid history or zero-match spatial locations are exact identity
bypasses (even when projections have biases).  Debug attention is only
returned when explicitly requested; training statistics are optional and
never retain the computation graph.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


_COSINE_EPS = 1e-8
_NORM_EPS = 1e-8


def _validate_common(
        dim: int,
        patch_size: int,
        search_window: int,
        topk: int,
        history_length: int,
        max_candidates: int | None = None,
        similarity_type: str = 'scaled_dot_product',
        selection_mode: str = 'fixed_topk',
        temperature: float = 1.0,
        confidence_temperature: float = 0.10,
        relative_margin: float = 0.10,
        patch_chunk_size: int | None = None,
) -> None:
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
    if max_candidates is not None:
        if not isinstance(max_candidates, int) or isinstance(max_candidates, bool):
            raise ValueError(f'max_candidates must be an integer, got {max_candidates!r}')
        if max_candidates <= 0 or max_candidates > search_window ** 2:
            raise ValueError(
                f'max_candidates must be in [1, search_window^2={search_window ** 2}], got {max_candidates}'
            )
    if similarity_type not in ('scaled_dot_product', 'cosine'):
        raise ValueError(
            f"similarity_type must be 'scaled_dot_product' or 'cosine', got {similarity_type!r}"
        )
    if selection_mode not in ('fixed_topk', 'adaptive_threshold'):
        raise ValueError(
            f"selection_mode must be 'fixed_topk' or 'adaptive_threshold', got {selection_mode!r}"
        )
    if not math.isfinite(float(temperature)) or float(temperature) <= 0:
        raise ValueError(f'temperature must be finite and > 0, got {temperature!r}')
    if not math.isfinite(float(confidence_temperature)) or float(confidence_temperature) <= 0:
        raise ValueError(f'confidence_temperature must be finite and > 0, got {confidence_temperature!r}')
    if not math.isfinite(float(relative_margin)) or float(relative_margin) < 0:
        raise ValueError(f'relative_margin must be finite and >= 0, got {relative_margin!r}')
    if patch_chunk_size is not None:
        if isinstance(patch_chunk_size, bool) or not isinstance(patch_chunk_size, int) or patch_chunk_size < 1:
            raise ValueError(f'patch_chunk_size must be a positive integer or None, got {patch_chunk_size!r}')


def _pad_and_patch(x: torch.Tensor, patch_size: int):
    """Right/bottom zero-pad to a patch multiple and patchify.

    Returns tokens [B, N, C, P], patch_valid [N, P], grid (hp, wp).
    """
    if x.ndim != 4:
        raise ValueError(f'Expected feature map [B,C,H,W], got {tuple(x.shape)}')
    b, c, h, w = x.shape
    p = int(patch_size)
    hp = (h + p - 1) // p
    wp = (w + p - 1) // p
    hpix, wpix = hp * p, wp * p
    x_pad = F.pad(x, (0, wpix - w, 0, hpix - h), mode='constant', value=0.0)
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


def _unpatchify_scalar_crop(
        values: torch.Tensor,
        patch_size: int,
        hp: int,
        wp: int,
        h: int,
        w: int,
) -> torch.Tensor:
    """[B, N] scalar patch values -> [B, H, W] (padding cropped off)."""
    b, n = values.shape
    p = int(patch_size)
    if n != hp * wp:
        raise ValueError('Scalar patch count is inconsistent with target patch grid')
    x = values.view(b, hp, wp, 1, 1).expand(b, hp, wp, p, p)
    x = x.permute(0, 1, 3, 2, 4).contiguous().view(b, hp * p, wp * p)
    return x[..., :h, :w]


def _cat_or_first(tensors: list[torch.Tensor], dim: int) -> torch.Tensor:
    if len(tensors) == 1:
        return tensors[0]
    return torch.cat(tensors, dim=dim)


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


def _masked_softmax(scores: torch.Tensor, valid: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable float32 softmax ignoring invalid entries.

    All-invalid rows produce exact zeros (no NaN/Inf).  Works for rows with a
    single valid candidate (weight 1.0) and mixed valid/invalid candidates.
    """
    valid_bool = valid.to(dtype=torch.bool)
    scores_f = scores.to(dtype=torch.float32)
    neg_large = torch.full_like(scores_f, -1.0e30)
    masked = torch.where(valid_bool, scores_f, neg_large)
    max_val = masked.amax(dim=dim, keepdim=True)
    exp = torch.exp(masked - max_val) * valid_bool.to(dtype=scores_f.dtype)
    denom = exp.sum(dim=dim, keepdim=True)
    return exp / denom.clamp_min(1e-12)


def _safe_softmax(scores: torch.Tensor, valid: torch.Tensor, dim: int) -> torch.Tensor:
    """Backward-compatible alias of :func:`_masked_softmax`."""
    return _masked_softmax(scores, valid, dim=dim)


def _select_candidates(
        sim: torch.Tensor,
        valid: torch.Tensor,
        selection_mode: str,
        topk: int,
        max_candidates: int,
        similarity_threshold: float | None,
        relative_margin: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select local candidates with fixed Top-k or adaptive thresholding.

    Returns ``(top_scores, top_slot, slot_valid)`` with fixed last dimension
    ``k = min(topk or max_candidates, W2)``.  Empty selections have all
    ``slot_valid == False`` and ``top_scores == -inf``; they are never padded
    with invalid candidates.
    """
    valid_bool = valid.to(dtype=torch.bool)
    sim_f = sim.to(dtype=torch.float32)
    neg_inf = torch.full_like(sim_f, float('-inf'))
    masked = torch.where(valid_bool, sim_f, neg_inf)
    w2 = sim_f.shape[-1]
    if selection_mode == 'fixed_topk':
        k = min(int(topk), w2)
        top_scores, top_slot = torch.topk(masked, k=k, dim=-1, largest=True, sorted=True)
        slot_valid = torch.isfinite(top_scores) & valid_bool.gather(-1, top_slot)
        return top_scores, top_slot, slot_valid

    if similarity_threshold is None:
        raise ValueError('adaptive_threshold selection requires similarity_threshold')
    k = min(int(max_candidates), w2)
    has_any = valid_bool.any(dim=-1, keepdim=True)
    s_max = masked.amax(dim=-1, keepdim=True)
    s_max_safe = torch.where(torch.isfinite(s_max), s_max, torch.zeros_like(s_max))
    cond = valid_bool & (sim_f >= similarity_threshold) & (
        sim_f >= s_max_safe - relative_margin
    )
    cond_scores = torch.where(cond, sim_f, neg_inf)
    top_scores, top_slot = torch.topk(cond_scores, k=k, dim=-1, largest=True, sorted=True)
    gathered_valid = cond.gather(-1, top_slot)
    slot_valid = torch.isfinite(top_scores) & gathered_valid
    # Explicitly mark rows with no valid candidate as fully invalid.
    slot_valid = slot_valid & has_any
    return top_scores, top_slot, slot_valid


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
            similarity_type: str = 'scaled_dot_product',
            selection_mode: str = 'fixed_topk',
            similarity_threshold: float = 0.60,
            relative_margin: float = 0.10,
            max_candidates: int = 4,
            temperature: float = 1.0,
            patch_chunk_size: int | None = None,
    ):
        super().__init__()
        _validate_common(
            dim, patch_size, search_window, topk, 1,
            max_candidates=max_candidates,
            similarity_type=similarity_type,
            selection_mode=selection_mode,
            temperature=temperature,
            confidence_temperature=0.10,
            relative_margin=relative_margin,
            patch_chunk_size=patch_chunk_size,
        )
        self.dim = dim
        self.patch_size = patch_size
        self.search_window = search_window
        self.topk = topk
        self.radius = search_window // 2
        self.similarity_type = similarity_type
        self.selection_mode = selection_mode
        self.similarity_threshold = float(similarity_threshold)
        self.relative_margin = float(relative_margin)
        self.max_candidates = int(max_candidates)
        self.temperature = float(temperature)
        self.patch_chunk_size = patch_chunk_size
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.k_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.v_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(
            self,
            current: torch.Tensor,
            history: list[torch.Tensor],
            history_valid: list[torch.Tensor] | None = None,
            return_info: bool = False,
            return_aux: bool = False,
            return_stats: bool = False,
            selection_mode: str | None = None,
            similarity_threshold: float | None = None,
            relative_margin: float | None = None,
            max_candidates: int | None = None,
            temperature: float | None = None,
            similarity_type: str | None = None,
            confidence_threshold: float | None = None,
            confidence_temperature: float | None = None,
    ):
        if len(history) == 0:
            if return_info:
                return [], {}
            if return_aux:
                return [], {'stats': None}
            return []
        if current.ndim != 4:
            raise ValueError(f'Expected current [B,C,H,W], got {tuple(current.shape)}')
        b, c, h, w = current.shape
        if c != self.dim:
            raise ValueError(f'Expected {self.dim} channels, got {c}')
        p = self.patch_size
        eff_mode = selection_mode or self.selection_mode
        eff_sim = similarity_type or self.similarity_type
        eff_topk = self.topk
        eff_max_cand = self.max_candidates if max_candidates is None else int(max_candidates)
        eff_temp = self.temperature if temperature is None else float(temperature)
        eff_margin = self.relative_margin if relative_margin is None else float(relative_margin)
        eff_thresh = self.similarity_threshold if similarity_threshold is None else similarity_threshold
        conf_thresh = self.similarity_threshold if confidence_threshold is None else confidence_threshold
        conf_temp = 0.10 if confidence_temperature is None else float(confidence_temperature)
        valid_masks = _normalize_history_valid(history_valid, b, len(history), current.device)

        q_tok_raw, q_patch_valid, (hp, wp) = _pad_and_patch(self.q_proj(current), p)
        q_tok_valid = q_patch_valid.to(device=current.device)
        n_patches = hp * wp
        cand_idx, cand_grid_ok = _local_candidate_index(hp, wp, self.search_window, current.device)
        window_candidates = cand_idx.shape[1]
        cand_patch_valid = q_tok_valid[cand_idx]  # [N, W2, P]
        both_valid = q_tok_valid[:, None, :] & cand_patch_valid  # [N, W2, P]
        valid_counts = both_valid.sum(dim=-1)  # [N, W2]
        cand_ok = cand_grid_ok & (valid_counts > 0)  # [N, W2]
        both_float = both_valid.to(dtype=torch.float32)  # [N, W2, P]
        d_eff = (c * valid_counts.clamp_min(1)).to(dtype=torch.float32).sqrt()  # [N, W2]
        query_active = q_tok_valid.any(dim=-1)  # [N]
        k_eff = min(eff_topk if eff_mode == 'fixed_topk' else eff_max_cand, window_candidates)

        q_tok = q_tok_raw.to(torch.float32)
        q_sq_tok = (q_tok * q_tok).sum(dim=2)  # [B, N, P]
        chunk_size = int(self.patch_chunk_size) if self.patch_chunk_size is not None else n_patches
        chunk_size = max(1, min(chunk_size, n_patches))

        aligned_list: list[torch.Tensor] = []
        spatial_valid_list: list[torch.Tensor] = []
        availability_list: list[torch.Tensor] = []
        raw_confidence_list: list[torch.Tensor] = []
        selected_count_list: list[torch.Tensor] = []
        debug_weights: list[torch.Tensor] = []
        debug_indices: list[torch.Tensor] = []
        debug_sim: list[torch.Tensor] = []

        if return_stats:
            zero_s = torch.zeros((), dtype=torch.float32, device=current.device)
            sim_sum = zero_s.clone()
            sim_cnt = zero_s.clone()
            sel_sum = zero_s.clone()
            pair_cnt = zero_s.clone()
            zero_match = zero_s.clone()
            best_values: list[torch.Tensor] = []
        else:
            sim_sum = sim_cnt = sel_sum = pair_cnt = zero_match = None
            best_values = []
        batch_index = torch.arange(b, device=current.device).view(b, 1, 1)

        for i, h_feat in enumerate(history):
            if h_feat.shape != current.shape:
                raise ValueError(
                    f'History feature shape {tuple(h_feat.shape)} does not match current {tuple(current.shape)}'
                )
            k_tok_raw, k_patch_valid, k_grid = _pad_and_patch(self.k_proj(h_feat), p)
            v_tok_raw, _, v_grid = _pad_and_patch(self.v_proj(h_feat), p)
            if k_grid != (hp, wp) or v_grid != (hp, wp) or k_patch_valid.shape != q_tok_valid.shape:
                raise ValueError('History feature patch grid does not match current feature grid')
            k_tok = k_tok_raw.to(torch.float32)
            v_tok = v_tok_raw.to(torch.float32)
            k_sq_tok = (k_tok * k_tok).sum(dim=2)  # [B, N, P]
            v_flat = v_tok.reshape(b, n_patches, c * p * p)
            frame_valid = valid_masks[i].to(device=current.device, dtype=torch.bool)

            aligned_chunks: list[torch.Tensor] = []
            spatial_chunks: list[torch.Tensor] = []
            avail_chunks: list[torch.Tensor] = []
            raw_conf_chunks: list[torch.Tensor] = []
            sel_chunks: list[torch.Tensor] = []
            w_chunks: list[torch.Tensor] = []
            idx_chunks: list[torch.Tensor] = []
            sim_chunks: list[torch.Tensor] = []

            for start in range(0, n_patches, chunk_size):
                end = min(start + chunk_size, n_patches)
                nc = end - start
                cand_idx_c = cand_idx[start:end]  # [nc, W2]
                flat_idx = cand_idx_c.reshape(-1)
                k_c = k_tok[:, flat_idx, :, :].view(b, nc, window_candidates, c, p * p)
                q_c = q_tok[:, start:end]  # [B, nc, C, P]
                both_c = both_float[start:end].unsqueeze(0)  # [1, nc, W2, P]
                cand_ok_c = cand_ok[start:end].view(1, nc, window_candidates).expand(b, -1, -1)

                qk = (q_c.unsqueeze(2) * k_c).sum(dim=3)  # [B, nc, W2, P]
                dot = (qk * both_c).sum(dim=-1)  # [B, nc, W2]
                if eff_sim == 'scaled_dot_product':
                    sim = dot / d_eff[start:end].view(1, nc, window_candidates)
                    base_valid = cand_ok_c
                else:
                    k_sq_c = k_sq_tok[:, flat_idx, :].view(b, nc, window_candidates, p * p)
                    q_norm_sq = (q_sq_tok[:, start:end].unsqueeze(2) * both_c).sum(dim=-1)
                    k_norm_sq = (k_sq_c * both_c).sum(dim=-1)
                    q_norm = q_norm_sq.clamp_min(0.0).sqrt()
                    k_norm = k_norm_sq.clamp_min(0.0).sqrt()
                    sim = (dot / (q_norm * k_norm + _COSINE_EPS)).clamp(-1.0, 1.0)
                    base_valid = cand_ok_c & (q_norm > _NORM_EPS) & (k_norm > _NORM_EPS)

                valid_c = base_valid & frame_valid.view(b, 1, 1)
                sim_masked = torch.where(valid_c, sim, torch.full_like(sim, float('-inf')))
                top_scores, top_slot, slot_valid = _select_candidates(
                    sim_masked, valid_c, eff_mode, eff_topk, eff_max_cand,
                    eff_thresh if eff_mode == 'adaptive_threshold' else None, eff_margin,
                )
                safe_scores = torch.where(slot_valid, top_scores, torch.zeros_like(top_scores))
                # Legacy fixed_topk keeps the original un-scaled softmax(Top-k scores);
                # temperature applies to adaptive candidate aggregation.
                weight_temp = 1.0 if eff_mode == 'fixed_topk' else eff_temp
                weights = _masked_softmax(safe_scores / weight_temp, slot_valid, dim=-1)
                selected_count = slot_valid.sum(dim=-1)  # [B, nc]
                has_match = selected_count > 0

                top_patch_idx = (
                    cand_idx_c.view(1, nc, window_candidates)
                    .expand(b, nc, window_candidates)
                    .gather(-1, top_slot)
                )  # [B, nc, k_eff]
                top_v = v_flat[batch_index, top_patch_idx].view(b, nc, k_eff, c, p * p)
                sel_patch_valid = q_tok_valid[top_patch_idx]  # [B, nc, k_eff, P]
                q_mask_c = q_tok_valid[start:end].view(1, nc, 1, p * p)
                sel_ok = sel_patch_valid & q_mask_c & slot_valid.unsqueeze(-1)
                w_eff = weights.unsqueeze(-1) * sel_ok.to(dtype=weights.dtype)
                denom = w_eff.sum(dim=2)  # [B, nc, P]
                num = (w_eff.unsqueeze(3) * top_v).sum(dim=2)  # [B, nc, C, P]
                aligned_tok_c = num / denom.unsqueeze(2).clamp_min(1e-12)
                aligned_chunks.append(aligned_tok_c)

                query_active_c = query_active[start:end].view(1, nc)
                spatial_valid_c = has_match & query_active_c & frame_valid.view(b, 1)
                spatial_chunks.append(spatial_valid_c)
                avail_chunks.append(spatial_valid_c.to(dtype=torch.float32))
                has_any = valid_c.any(dim=-1)  # [B, nc]
                s_max = sim_masked.amax(dim=-1)  # [B, nc]
                s_max_safe = torch.where(has_any, s_max, torch.zeros_like(s_max))
                raw_conf_c = torch.sigmoid((s_max_safe - conf_thresh) / conf_temp) * has_match.to(
                    dtype=torch.float32)
                raw_conf_chunks.append(raw_conf_c)
                sel_chunks.append(selected_count)

                if return_info:
                    w_chunks.append(weights)
                    idx_chunks.append(top_patch_idx)
                    sim_chunks.append(sim_masked)

                if return_stats:
                    with torch.no_grad():
                        sim_d = sim.detach()
                        sim_sum = sim_sum + torch.where(
                            valid_c, sim_d, torch.zeros_like(sim_d)
                        ).sum()
                        sim_cnt = sim_cnt + valid_c.sum().to(torch.float32)
                        best_mask = has_any & query_active_c & frame_valid.view(b, 1)
                        best_values.append(torch.where(
                            best_mask, s_max.detach(),
                            torch.full_like(s_max, float('inf')),
                        ))
                        pair_mask = query_active_c & frame_valid.view(b, 1)
                        pair_cnt = pair_cnt + pair_mask.sum().to(torch.float32)
                        sel_sum = sel_sum + torch.where(
                            pair_mask, selected_count.to(torch.float32),
                            torch.zeros_like(selected_count, dtype=torch.float32),
                        ).sum()
                        zero_match = zero_match + (
                            pair_mask & ~has_match
                        ).sum().to(torch.float32)

            aligned_tok = _cat_or_first(aligned_chunks, dim=1)  # [B, N, C, P]
            aligned_map = _unpatchify_crop(aligned_tok, p, c, hp, wp, h, w)
            aligned_list.append(aligned_map.to(dtype=torch.float32))
            spatial_valid_list.append(_cat_or_first(spatial_chunks, dim=1))
            availability_list.append(_cat_or_first(avail_chunks, dim=1))
            raw_confidence_list.append(_cat_or_first(raw_conf_chunks, dim=1))
            selected_count_list.append(_cat_or_first(sel_chunks, dim=1))
            if return_info:
                debug_weights.append(_cat_or_first(w_chunks, dim=1))
                debug_indices.append(_cat_or_first(idx_chunks, dim=1))
                debug_sim.append(_cat_or_first(sim_chunks, dim=1))

        stats = None
        if return_stats:
            with torch.no_grad():
                zero = torch.zeros((), dtype=torch.float32, device=current.device)
                similarity_mean = (sim_sum / sim_cnt.clamp_min(1.0)).detach()
                if best_values:
                    best_all = _cat_or_first(best_values, dim=0).reshape(-1).to(torch.float32)
                else:
                    best_all = zero
                valid_best = torch.isfinite(best_all)
                best_cnt = valid_best.sum().to(torch.float32)
                best_mean = (
                    torch.where(valid_best, best_all, torch.zeros_like(best_all)).sum()
                    / best_cnt.clamp_min(1.0)
                ).detach()
                sorted_vals = torch.sort(best_all).values
                q_levels = getattr(self, '_quantile_levels', None)
                if q_levels is None or q_levels.device != current.device:
                    q_levels = torch.tensor(
                        [0.1, 0.5, 0.9], dtype=torch.float32, device=current.device,
                    )
                    self._quantile_levels = q_levels
                ranks = torch.clamp(
                    torch.ceil(q_levels * best_cnt).to(torch.long) - 1, min=0,
                )
                ranks = torch.clamp(ranks, max=max(int(sorted_vals.numel()) - 1, 0))
                if sorted_vals.numel() > 0:
                    qs = torch.gather(sorted_vals, 0, ranks)
                else:
                    qs = torch.zeros((3,), dtype=torch.float32, device=current.device)
                q_valid = (best_cnt > 0).to(dtype=torch.float32)
                qs = torch.where(q_valid > 0, qs, torch.zeros_like(qs))
                stats = {
                    'similarity_mean': similarity_mean,
                    'best_similarity_mean': best_mean.detach(),
                    'best_similarity_p10': qs[0].detach(),
                    'best_similarity_p50': qs[1].detach(),
                    'best_similarity_p90': qs[2].detach(),
                    'selected_count_mean': (sel_sum / pair_cnt.clamp_min(1.0)).detach(),
                    'zero_match_ratio': (zero_match / pair_cnt.clamp_min(1.0)).detach(),
                }

        if return_info:
            info = {
                'topk_indices': debug_indices,
                'topk_weights': debug_weights,
                'local_sim': debug_sim,
                'candidate_ok': cand_ok,
                'patch_valid': q_tok_valid,
                'grid': (hp, wp),
                'num_candidates': window_candidates,
                'topk_effective': k_eff,
                'spatial_valid': spatial_valid_list,
                'availability': availability_list,
                'raw_confidence': raw_confidence_list,
                'selected_count': selected_count_list,
                'stats': stats,
            }
            return aligned_list, info
        if return_aux:
            aux = {
                'patch_valid': q_tok_valid,
                'grid': (hp, wp),
                'spatial_valid': spatial_valid_list,
                'availability': availability_list,
                'raw_confidence': raw_confidence_list,
                'selected_count': selected_count_list,
                'stats': stats,
            }
            return aligned_list, aux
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
            spatial_valid: list[torch.Tensor] | None = None,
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

        q_tok_raw, q_valid, (hp, wp) = _pad_and_patch(self.q_proj(current), p)
        q_tok = q_tok_raw.to(torch.float32)
        n_patches = hp * wp
        offset = max(0, self.history_length - len(aligned_history))

        scores_list: list[torch.Tensor] = []
        valid_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        for i, aligned in enumerate(aligned_history):
            if aligned.shape != current.shape:
                raise ValueError(
                    f'Aligned history shape {tuple(aligned.shape)} does not match current {tuple(current.shape)}'
                )
            k_tok_raw, k_valid, k_grid = _pad_and_patch(self.k_proj(aligned), p)
            v_tok_raw, v_valid, v_grid = _pad_and_patch(self.v_proj(aligned), p)
            if k_grid != (hp, wp) or v_grid != (hp, wp) or k_valid.shape != q_valid.shape:
                raise ValueError('Aligned history patch grid does not match current feature grid')
            k_tok = k_tok_raw.to(torch.float32)
            v_tok = v_tok_raw.to(torch.float32)
            both = q_valid & k_valid  # [N, P]
            both_mask = both.to(dtype=torch.float32).view(1, n_patches, 1, p * p)
            dot = ((q_tok * k_tok) * both_mask).sum(dim=2).sum(dim=-1)  # [B, N]
            counts = both.sum(dim=-1).clamp_min(1).to(dtype=torch.float32)
            d_eff = (c * counts).sqrt().view(1, n_patches)
            slot = min(offset + i, self.history_length - 1)
            score = dot / d_eff + self.frame_bias[slot].to(torch.float32)
            fv = masks[i].to(device=current.device, dtype=torch.bool).view(b, 1)
            if spatial_valid is not None:
                sv = spatial_valid[i].to(device=current.device, dtype=torch.bool)
                if sv.shape != (b, n_patches):
                    raise ValueError(
                        f'spatial_valid[{i}] must be [B={b}, N={n_patches}], got {tuple(sv.shape)}'
                    )
                fv = fv & sv
            score = score.masked_fill(~fv, float('-inf'))
            scores_list.append(score)
            valid_list.append(fv)
            v_list.append(v_tok)

        scores = torch.stack(scores_list, dim=-1)  # [B, N, L]
        frame_valid = torch.stack(valid_list, dim=-1)  # [B, N, L]
        attn = _masked_softmax(scores, frame_valid, dim=-1)
        v_stack = torch.stack(v_list, dim=2)  # [B, N, L, C, P]
        g_tok = (attn.view(b, n_patches, len(aligned_history), 1, 1) * v_stack).sum(dim=2)
        g_map = _unpatchify_crop(g_tok, p, c, hp, wp, h, w).to(dtype=current.dtype)
        if return_info:
            info = {
                'attn': attn,
                'scores': scores,
                'frame_valid': frame_valid,
                'grid': (hp, wp),
                'slots': [min(offset + i, self.history_length - 1) for i in range(len(aligned_history))],
            }
            return g_map, info
        return g_map


class CausalHistoryModel(nn.Module):
    """Bottleneck CHM: history projection + local align + router + match confidence + gate."""

    def __init__(
            self,
            dim: int,
            patch_size: int = 3,
            search_window: int = 5,
            topk: int = 3,
            history_length: int = 2,
            bias: bool = True,
            similarity_type: str = 'scaled_dot_product',
            selection_mode: str = 'fixed_topk',
            similarity_threshold: float = 0.60,
            relative_margin: float = 0.10,
            max_candidates: int = 4,
            temperature: float = 1.0,
            confidence_temperature: float = 0.10,
            use_match_confidence: bool = False,
            patch_chunk_size: int | None = None,
            use_local_align: bool = True,
            use_temporal_router: bool = True,
            use_gate: bool = True,
            gate_alpha_init: float = 0.01,
    ):
        super().__init__()
        _validate_common(
            dim, patch_size, search_window, topk, history_length,
            max_candidates=max_candidates,
            similarity_type=similarity_type,
            selection_mode=selection_mode,
            temperature=temperature,
            confidence_temperature=confidence_temperature,
            relative_margin=relative_margin,
            patch_chunk_size=patch_chunk_size,
        )
        if similarity_type == 'cosine' and not (-1.0 <= float(similarity_threshold) <= 1.0):
            raise ValueError(
                f'similarity_threshold must be in [-1, 1] for cosine similarity, got {similarity_threshold}'
            )
        if not math.isfinite(float(similarity_threshold)):
            raise ValueError(f'similarity_threshold must be finite, got {similarity_threshold}')
        if not math.isfinite(float(gate_alpha_init)) or float(gate_alpha_init) < 0:
            raise ValueError(f'gate_alpha_init must be finite and >= 0, got {gate_alpha_init}')
        self.dim = dim
        self.patch_size = patch_size
        self.search_window = search_window
        self.topk = topk
        self.history_length = history_length
        self.similarity_type = similarity_type
        self.selection_mode = selection_mode
        self.similarity_threshold = float(similarity_threshold)
        self.relative_margin = float(relative_margin)
        self.max_candidates = int(max_candidates)
        self.temperature = float(temperature)
        self.confidence_temperature = float(confidence_temperature)
        self.use_match_confidence = bool(use_match_confidence)
        self.patch_chunk_size = patch_chunk_size
        self.use_local_align = bool(use_local_align)
        self.use_temporal_router = bool(use_temporal_router)
        self.use_gate = bool(use_gate)

        self.history_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)  # P_k
        self.state_align = LocalStateAlign(
            dim=dim, patch_size=patch_size, search_window=search_window, topk=topk, bias=bias,
            similarity_type=similarity_type, selection_mode=selection_mode,
            similarity_threshold=similarity_threshold, relative_margin=relative_margin,
            max_candidates=max_candidates, temperature=temperature,
            patch_chunk_size=patch_chunk_size,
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

    @staticmethod
    def _empty_stats(gate=None, alpha=None) -> dict:
        return {
            'gate': gate,
            'alpha': alpha,
            'similarity_mean': None,
            'best_similarity_mean': None,
            'best_similarity_p10': None,
            'best_similarity_p50': None,
            'best_similarity_p90': None,
            'selected_count_mean': None,
            'zero_match_ratio': None,
            'match_confidence_mean': None,
            'attention_entropy': None,
            'gate_mean': None,
            'gate_std': None,
            'history_injection_ratio': None,
        }

    def _compute_stats(
            self,
            out: torch.Tensor,
            current: torch.Tensor,
            gate: torch.Tensor,
            conf_map: torch.Tensor,
            attn: torch.Tensor,
            any_valid: torch.Tensor,
            align_stats: dict | None,
            any_history_mask: torch.Tensor,
    ) -> dict:
        device = current.device
        zero = torch.zeros((), dtype=torch.float32, device=device)
        stats: dict = {}
        if align_stats is not None:
            for key in (
                'similarity_mean', 'best_similarity_mean', 'best_similarity_p10',
                'best_similarity_p50', 'best_similarity_p90', 'selected_count_mean',
                'zero_match_ratio',
            ):
                value = align_stats.get(key)
                stats[key] = zero if value is None else value.detach().to(torch.float32)
        else:
            for key in (
                'similarity_mean', 'best_similarity_mean', 'best_similarity_p10',
                'best_similarity_p50', 'best_similarity_p90', 'selected_count_mean',
                'zero_match_ratio',
            ):
                stats[key] = zero

        with torch.no_grad():
            valid_mask = any_history_mask.to(dtype=torch.float32)  # [B]
            denom = valid_mask.sum().clamp_min(1.0)

            conf_det = conf_map.detach().to(torch.float32)
            per_sample_conf = conf_det.flatten(1).mean(dim=1)
            stats['match_confidence_mean'] = (per_sample_conf * valid_mask).sum() / denom

            attn_det = attn.detach().to(torch.float32)
            row_sum = attn_det.sum(dim=-1)  # [B, N]
            row_valid = (row_sum > 0) & any_history_mask.view(-1, 1)
            ent = -(attn_det * torch.log(attn_det.clamp_min(1e-12))).sum(dim=-1)
            ent = torch.where(row_valid, ent, torch.zeros_like(ent))
            ent_count = row_valid.sum().to(torch.float32)
            stats['attention_entropy'] = ent.sum() / ent_count.clamp_min(1.0)

            gate_det = gate.detach().to(torch.float32)  # [B,1,H,W]
            gate_flat = gate_det.flatten(1)
            gate_sample_mean = gate_flat.mean(dim=1)
            gate_sample_second = gate_flat.square().mean(dim=1)
            gate_mean = (gate_sample_mean * valid_mask).sum() / denom
            gate_second = (gate_sample_second * valid_mask).sum() / denom
            gate_var = (gate_second - gate_mean.square()).clamp_min(0.0)
            stats['gate_mean'] = gate_mean
            stats['gate_std'] = gate_var.sqrt()

            out_det = out.detach().to(torch.float32)
            cur_det = current.detach().to(torch.float32)
            diff_norm = (out_det - cur_det).flatten(1).norm(dim=1)
            cur_norm = cur_det.flatten(1).norm(dim=1)
            ratio = diff_norm / (cur_norm + 1e-8)
            stats['history_injection_ratio'] = (ratio * valid_mask).sum() / denom

        return stats

    def forward(
            self,
            current: torch.Tensor,
            history: list[torch.Tensor] | None,
            history_valid: list[torch.Tensor] | torch.Tensor | None = None,
            return_attn: bool = False,
            return_stats: bool = False,
            selection_mode: str | None = None,
            similarity_type: str | None = None,
            similarity_threshold: float | None = None,
            relative_margin: float | None = None,
            max_candidates: int | None = None,
            temperature: float | None = None,
            confidence_blend: float = 1.0,
    ):
        """Fuse valid past bottleneck features into the current feature.

        Empty history or all-invalid history returns `current` exactly.  When
        `return_stats=True`, returns `(out, stats)` with detached per-frame
        statistics (no attention matrices stored).  `return_attn=True` is the
        explicit debug path returning attention tensors.
        """
        if current.ndim != 4 or current.shape[1] != self.dim:
            raise ValueError(f'CHM expects [B,{self.dim},H,W], got {tuple(current.shape)}')
        b, feat_c, feat_h, feat_w = current.shape
        if history is None or len(history) == 0:
            if return_stats and not return_attn:
                return current, self._empty_stats(alpha=self.alpha.detach())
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

        # Keep CHM computations in float32 even when outer AMP produced fp16
        # bottleneck features; complex conversion/CG are likewise float32.
        if current.dtype != torch.float32:
            current = current.to(torch.float32)
        history = [
            h.to(torch.float32) if h.dtype != torch.float32 else h for h in history
        ]
        projected = [self.history_proj(h) for h in history]
        eff_mode = selection_mode or self.selection_mode
        eff_sim = similarity_type or self.similarity_type
        eff_thresh = self.similarity_threshold if similarity_threshold is None else similarity_threshold
        align_info: dict = {}
        aux: dict = {}
        align_stats: dict | None = None
        if self.state_align is not None:
            if return_attn:
                aligned, align_info = self.state_align(
                    current, projected, masks, return_info=True, return_stats=return_stats,
                    selection_mode=eff_mode, similarity_type=eff_sim,
                    similarity_threshold=eff_thresh if eff_mode == 'adaptive_threshold' else None,
                    relative_margin=relative_margin, max_candidates=max_candidates,
                    temperature=temperature, confidence_threshold=eff_thresh,
                    confidence_temperature=self.confidence_temperature,
                )
                aux = align_info
            else:
                aligned, aux = self.state_align(
                    current, projected, masks, return_aux=True, return_stats=return_stats,
                    selection_mode=eff_mode, similarity_type=eff_sim,
                    similarity_threshold=eff_thresh if eff_mode == 'adaptive_threshold' else None,
                    relative_margin=relative_margin, max_candidates=max_candidates,
                    temperature=temperature, confidence_threshold=eff_thresh,
                    confidence_temperature=self.confidence_temperature,
                )
            spatial_valid = aux['spatial_valid']
            availability = aux['availability']
            raw_conf = aux['raw_confidence']
            patch_valid = aux['patch_valid']
            hp, wp = aux['grid']
            align_stats = aux.get('stats')
        else:
            aligned = projected
            _, patch_valid, (hp, wp) = _pad_and_patch(current, self.patch_size)
            n_patches = hp * wp
            query_active = patch_valid.to(current.device).any(dim=-1)
            spatial_valid = [
                masks[i].view(b, 1) & query_active.view(1, n_patches) for i in range(len(history))
            ]
            availability = [sv.to(dtype=torch.float32) for sv in spatial_valid]
            raw_conf = [avail.clone() for avail in availability]
            align_info = {}

        # Blend availability and explicit confidence during warmup ramps.
        if torch.is_tensor(confidence_blend):
            blend = confidence_blend.to(device=current.device, dtype=torch.float32).clamp(0.0, 1.0)
        else:
            blend = torch.as_tensor(
                max(0.0, min(1.0, float(confidence_blend))),
                device=current.device, dtype=torch.float32,
            )
        spatial_confs: list[torch.Tensor] = []
        for i in range(len(history)):
            avail = availability[i].to(torch.float32)
            if self.use_match_confidence:
                conf_i = avail * (1.0 - blend) + raw_conf[i].to(torch.float32) * blend
            else:
                conf_i = avail
            spatial_confs.append(conf_i)

        router_info: dict = {}
        if self.router is not None:
            g, router_info = self.router(
                current, aligned, masks, spatial_valid=spatial_valid, return_info=True,
            )
            attn = router_info['attn']  # [B, N, L]
        else:
            # Ablation: masked mean over valid history frames at each position.
            n_patches = hp * wp
            valid_stack = torch.stack(
                [spatial_valid[i].to(torch.float32) for i in range(len(history))], dim=-1,
            )  # [B, N, L]
            attn = valid_stack / valid_stack.sum(dim=-1, keepdim=True).clamp_min(1.0)
            g_feat = None
            for i, aligned_map in enumerate(aligned):
                v_tok, _, _ = _pad_and_patch(aligned_map, self.patch_size)
                token_weight = attn[..., i].unsqueeze(-1).unsqueeze(-1)  # [B,N,1,1]
                if g_feat is None:
                    g_feat = token_weight * v_tok.to(torch.float32)
                else:
                    g_feat = g_feat + token_weight * v_tok.to(torch.float32)
            assert g_feat is not None
            g = _unpatchify_crop(g_feat, self.patch_size, feat_c, hp, wp, feat_h, feat_w).to(
                dtype=current.dtype)

        conf_stack = torch.stack(
            [c.view(b, hp * wp) for c in spatial_confs], dim=-1,
        )  # [B, N, L]
        conf_patch = (attn * conf_stack).sum(dim=-1)  # [B, N]
        conf_map = _unpatchify_scalar_crop(conf_patch, self.patch_size, hp, wp, feat_h, feat_w)

        u = self.out_proj(g)
        if self.use_gate:
            gate_in = torch.cat([current, u, (current - u).abs()], dim=1)
            gate = torch.sigmoid(self.gate_out(self.gate_act(self.gate_conv(gate_in))))
        else:
            gate = torch.ones(
                (b, 1, feat_h, feat_w), dtype=current.dtype, device=current.device,
            )
        current_f = current.to(torch.float32)
        u_f = u.to(torch.float32)
        gate_f = gate.to(torch.float32)
        conf_f = conf_map.to(torch.float32)
        injected = current_f + self.alpha.to(torch.float32) * conf_f.unsqueeze(1) * gate_f * u_f
        # Exact identity where there is no reliable history match (including
        # all-invalid history and bias-only U), preserving current dtype.
        out = torch.where(
            conf_f.unsqueeze(1) > 0,
            injected.to(dtype=current.dtype),
            current,
        )
        # Samples with no valid history are exact identity as well.
        out = torch.where(any_valid.view(b, 1, 1, 1), out, current)

        if return_attn:
            info = {
                'align': align_info,
                'router': router_info,
                'gate': gate,
                'alpha': self.alpha.detach(),
                'any_valid': any_valid,
                'confidence': conf_map,
                'spatial_confidence': spatial_confs,
                'attn': attn,
            }
            if return_stats:
                info['stats'] = self._compute_stats(
                    out, current, gate, conf_map, attn, any_valid, align_stats, any_valid,
                )
            return out, info
        if return_stats:
            stats = self._compute_stats(
                out, current, gate, conf_map, attn, any_valid, align_stats, any_valid,
            )
            stats['gate'] = gate.detach()
            stats['alpha'] = self.alpha.detach()
            return out, stats
        return out
