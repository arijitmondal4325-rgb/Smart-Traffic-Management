"""Experience replay buffer for DQN training."""

from __future__ import annotations

import random
from collections import deque
from typing import Deque, List, Tuple

import numpy as np

Experience = Tuple[np.ndarray, int, float, np.ndarray, bool]


class ReplayBuffer:
    """Circular buffer of (state, action, reward, next_state, done) tuples."""

    def __init__(self, capacity: int = 20000) -> None:
        self.capacity = int(capacity)
        self._buffer: Deque[Experience] = deque(maxlen=self.capacity)

    # ------------------------------------------------------------------
    def push(self, state, action: int, reward: float, next_state, done: bool) -> None:
        self._buffer.append(
            (
                np.asarray(state, dtype=np.float32),
                int(action),
                float(reward),
                np.asarray(next_state, dtype=np.float32),
                bool(done),
            )
        )

    # ------------------------------------------------------------------
    def sample(self, batch_size: int) -> List[Experience]:
        size = min(batch_size, len(self._buffer))
        return random.sample(self._buffer, size)

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._buffer)

    @property
    def is_ready(self) -> bool:
        return len(self._buffer) >= 1

    # ------------------------------------------------------------------
    def clear(self) -> None:
        self._buffer.clear()