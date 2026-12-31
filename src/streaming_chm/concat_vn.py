"""Causal Concat-VN with final complex reconstructions as history."""

import torch

from .model import StreamingCHM


class ConcatVN(StreamingCHM):
    """Shared encoder and cascade decoders with image-domain history."""

    def __init__(self, **kwargs):
        if kwargs.get('image_representation', 'complex_ri') != 'complex_ri':
            raise ValueError('ConcatVN requires complex_ri image representation')
        kwargs['use_chm'] = False
        super().__init__(**kwargs)

    @property
    def history_enabled(self) -> bool:
        return self.history_length > 0

    @property
    def history_is_image(self) -> bool:
        return True

    def _encoder_input_channels(self) -> int:
        return 2 * (1 + self.history_length)

    def resolve_chm_schedule(self, progress=None) -> dict:
        return {
            'selection_mode': 'fixed_topk',
            'similarity_type': 'cosine',
            'selection_threshold': None,
            'confidence_blend': 0.0,
            'effective_similarity_threshold': None,
            'stage': 'disabled',
        }

    def _build_history_slots(self, snapshot, capacity, batch, device, lag=0):
        """Build oldest-to-newest complex image slots, with missing slots zeroed."""
        queues = [queue[:-lag] if lag else queue for queue in snapshot.histories]
        first = next((item.feature for queue in queues for item in queue), None)
        if first is None or capacity <= 0:
            return None
        if first.ndim != 3 or first.shape[0] != 1 or not first.is_complex():
            raise ValueError('ConcatVN history must contain complex [1,H,W] images')
        shape = tuple(first.shape)
        features, valids = [], []
        for slot in range(capacity):
            image = torch.zeros((batch, *shape), dtype=first.dtype, device=device)
            valid = torch.zeros(batch, dtype=torch.bool, device=device)
            for i, queue in enumerate(queues):
                idx = slot - (capacity - len(queue))
                if 0 <= idx < len(queue):
                    stored = queue[idx].feature
                    if tuple(stored.shape) != shape or not stored.is_complex():
                        raise ValueError('Inconsistent ConcatVN history image shape or dtype')
                    image[i] = stored.to(device=device)
                    valid[i] = True
            features.append(image)
            valids.append(valid)
        return features, valids

    def _cascade_encoder_input(self, x, scale, slots):
        current = self._build_encoder_input(x, scale)
        scale_b = scale.to(torch.float32).view(x.shape[0], 1, 1)
        images = [] if slots is None else list(reversed(slots[0]))
        parts = [current]
        for i in range(self.history_length):
            if i < len(images):
                image = images[i][:, 0]
                if image.shape != x.shape:
                    raise ValueError('ConcatVN history spatial shape must match the current image')
                parts.append(torch.stack(
                    (image.real.to(torch.float32) / scale_b, image.imag.to(torch.float32) / scale_b),
                    dim=1,
                ))
            else:
                parts.append(torch.zeros_like(current))
        return torch.cat(parts, dim=1)

    def _history_feature(self, x, scale):
        return x.detach().unsqueeze(1)
