"""Per-sample FIFO history state for causal streaming reconstruction.

Only one detached bottleneck feature (from the completed frame's final CG
output encoded by the shared encoder) is stored per completed frame.  Every
batch sample owns an independent FIFO and sequence id so that invalid frames,
sequence switches and samples can never leak history into each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class FrameHistory:
    """Detached bottleneck feature of one completed frame for one sample."""

    frame_id: int
    sequence_id: int
    feature: torch.Tensor  # [C, H, W], detached

    def __post_init__(self) -> None:
        if not torch.is_tensor(self.feature):
            raise TypeError('FrameHistory.feature must be a tensor')
        if self.feature.ndim != 3:
            raise ValueError(
                f'FrameHistory.feature must be a single-sample bottleneck [C,H,W], got {tuple(self.feature.shape)}'
            )
        self.feature = self.feature.detach()


@dataclass
class StreamingState:
    """Batch of independent FIFOs of completed frames (oldest first).

    Attributes:
        capacity: Maximum number of retained completed frames per sample.
        histories: One FIFO list per batch sample.
        sequence_ids: Current sequence id per batch sample (None before first
            frame).
    """

    capacity: int = 2
    histories: list[list[FrameHistory]] = field(default_factory=list)
    sequence_ids: list[int | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        if int(self.capacity) < 0:
            raise ValueError(f'capacity must be >= 0, got {self.capacity}')
        self.capacity = int(self.capacity)
        if self.histories and not self.sequence_ids:
            self.sequence_ids = [None] * len(self.histories)
        if len(self.histories) != len(self.sequence_ids):
            raise ValueError(
                f'histories ({len(self.histories)}) and sequence_ids ({len(self.sequence_ids)}) must have equal length'
            )
        for i, queue in enumerate(self.histories):
            if len(queue) > self.capacity:
                self.histories[i] = queue[-self.capacity:] if self.capacity > 0 else []
            for item in self.histories[i]:
                if not isinstance(item, FrameHistory):
                    raise TypeError('StreamingState.histories entries must contain FrameHistory items')

    @property
    def batch_size(self) -> int:
        return len(self.histories)

    def __len__(self) -> int:
        """Maximum FIFO length across samples (for B=1 this is the queue length)."""
        return max((len(queue) for queue in self.histories), default=0)

    @property
    def frame_ids(self) -> list[list[int]]:
        return [[item.frame_id for item in queue] for queue in self.histories]

    def for_batch(self, batch_size: int, capacity: int | None = None) -> 'StreamingState':
        """Return an equivalent state adapted to `batch_size` (empty if unset)."""
        cap = self.capacity if capacity is None else int(capacity)
        if batch_size < 1:
            raise ValueError('batch_size must be >= 1')
        if not self.histories:
            return StreamingState(capacity=cap, histories=[[] for _ in range(batch_size)],
                                  sequence_ids=[None] * batch_size)
        if len(self.histories) != batch_size:
            raise ValueError(
                f'State batch size {len(self.histories)} does not match current batch size {batch_size}'
            )
        return StreamingState(
            capacity=cap,
            histories=[list(queue) for queue in self.histories],
            sequence_ids=list(self.sequence_ids),
        )

    def snapshot(self, batch_size: int, sequence_ids: list[int], capacity: int | None = None) -> 'StreamingState':
        """Return a read-only snapshot for the current frame.

        Samples whose sequence id changes are cleared before the frame is
        processed.  The original state is never mutated.
        """
        base = self.for_batch(batch_size, capacity=capacity)
        cap = base.capacity
        histories: list[list[FrameHistory]] = []
        new_sequence_ids: list[int | None] = []
        for i in range(batch_size):
            sid = int(sequence_ids[i])
            old_sid = base.sequence_ids[i]
            queue = list(base.histories[i])
            if old_sid is not None and old_sid != sid:
                queue = []
            if cap <= 0:
                queue = []
            histories.append(queue)
            new_sequence_ids.append(sid)
        return StreamingState(capacity=cap, histories=histories, sequence_ids=new_sequence_ids)

    def push_sample(self, index: int, frame_id: int, sequence_id: int, feature: torch.Tensor) -> 'StreamingState':
        """Return a new state with one completed frame pushed for one sample."""
        if not self.histories:
            raise ValueError('Cannot push to an uninitialized state; call snapshot/for_batch first')
        if not (0 <= index < len(self.histories)):
            raise IndexError(index)
        cap = self.capacity
        histories = [list(queue) for queue in self.histories]
        sequence_ids = list(self.sequence_ids)
        if cap > 0:
            queue = histories[index]
            if sequence_ids[index] is not None and sequence_ids[index] != sequence_id:
                queue = []
            queue.append(FrameHistory(frame_id=int(frame_id), sequence_id=int(sequence_id), feature=feature))
            if len(queue) > cap:
                queue = queue[-cap:]
            histories[index] = queue
        sequence_ids[index] = int(sequence_id)
        return StreamingState(capacity=cap, histories=histories, sequence_ids=sequence_ids)

    def clear(self) -> 'StreamingState':
        """Return a new state with all FIFO queues cleared (batch metadata kept)."""
        return StreamingState(
            capacity=self.capacity,
            histories=[[] for _ in range(len(self.histories))],
            sequence_ids=[None] * len(self.histories),
        )
