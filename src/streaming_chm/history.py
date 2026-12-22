"""Frame-level FIFO history state for causal streaming reconstruction."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class FrameHistory:
    """Bottleneck features of one completed frame at all cascades (detached)."""

    frame_id: int
    sequence_id: int
    features: list[torch.Tensor]

    def __post_init__(self) -> None:
        if len(self.features) == 0:
            raise ValueError('FrameHistory must contain at least one cascade feature')
        self.features = [f.detach() for f in self.features]


@dataclass
class StreamingState:
    """FIFO of completed frames; each item stores K bottleneck features."""

    items: list[FrameHistory] = field(default_factory=list)
    capacity: int = 2
    sequence_id: int | None = None

    def __len__(self) -> int:
        return len(self.items)

    @property
    def num_cascades(self) -> int:
        return len(self.items[0].features) if self.items else 0

    def history_for_cascade(self, cascade_idx: int) -> list[torch.Tensor]:
        """Return past bottleneck features of the given cascade, oldest first."""
        return [item.features[cascade_idx] for item in self.items]

    def clear(self) -> 'StreamingState':
        return StreamingState(items=[], capacity=self.capacity, sequence_id=self.sequence_id)

    def start_sequence(self, sequence_id: int | None, capacity: int | None = None) -> 'StreamingState':
        """Return a state usable for `sequence_id`; switching sequence clears history."""
        cap = self.capacity if capacity is None else capacity
        if self.sequence_id is not None and sequence_id is not None and self.sequence_id != sequence_id:
            return StreamingState(items=[], capacity=cap, sequence_id=sequence_id)
        return StreamingState(items=list(self.items), capacity=cap, sequence_id=sequence_id)

    def push(
            self,
            frame_id: int,
            sequence_id: int,
            features: list[torch.Tensor],
            capacity: int | None = None,
    ) -> 'StreamingState':
        """Push one completed frame (all cascades) once and enforce FIFO capacity."""
        cap = self.capacity if capacity is None else capacity
        if cap <= 0:
            return StreamingState(items=[], capacity=0, sequence_id=sequence_id)
        items = list(self.items)
        if self.sequence_id is not None and self.sequence_id != sequence_id:
            items = []
        items.append(FrameHistory(frame_id=frame_id, sequence_id=sequence_id, features=list(features)))
        if len(items) > cap:
            items = items[-cap:]
        return StreamingState(items=items, capacity=cap, sequence_id=sequence_id)
