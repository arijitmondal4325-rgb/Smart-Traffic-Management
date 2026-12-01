"""Waiting-time estimation from per-frame vehicle positions.

A vehicle is NOT considered waiting just because it appears in a frame. It must
first be observed nearly-stationary for a number of consecutive frames (the
"stopped threshold"); after that it accumulates waiting time at the video's own
frame rate (1/fps per frame). This avoids counting cars that are merely turning
or slowly rolling as "queued".

The estimator is stateful per track key and is fed once per processed frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class _TrackClock:
    x: float = 0.0
    y: float = 0.0
    stopped_frames: int = 0
    waiting_seconds: float = 0.0
    frame_step: float = 1.0 / 30.0
    counting: bool = False


class WaitingTimeEstimator:
    """Per-track stopped-detection and waiting-time accumulator."""

    def __init__(
        self,
        movement_threshold_px: float,
        stopped_frames_required: int,
        default_fps: float = 30.0,
    ) -> None:
        self.threshold = float(movement_threshold_px)
        self.required = int(stopped_frames_required)
        self.default_fps = float(default_fps)
        self._clocks: Dict[str, _TrackClock] = {}

    # ------------------------------------------------------------------
    def observe(
        self,
        key: str,
        cx: float,
        cy: float,
        fps: float = 0.0,
    ) -> float:
        """Register a new position for ``key``; returns current waiting seconds."""
        tick = 1.0 / (fps if fps and fps > 0 else self.default_fps)
        clock = self._clocks.get(key)
        if clock is None:
            # First sighting counts as a stationary frame so that N consecutive
            # stationary observations satisfy the threshold after N calls.
            clock = _TrackClock(x=cx, y=cy, frame_step=tick, stopped_frames=1)
            self._clocks[key] = clock
            return 0.0

        movement = math.hypot(cx - clock.x, cy - clock.y)
        clock.frame_step = tick

        if movement < self.threshold:
            clock.stopped_frames += 1
        else:
            clock.stopped_frames = 0

        if clock.stopped_frames >= self.required:
            clock.counting = True
            clock.waiting_seconds += tick
        else:
            # Recompute "currently waiting" as false when back to moving.
            if movement >= self.threshold:
                clock.counting = False

        clock.x, clock.y = cx, cy
        return clock.waiting_seconds

    # ------------------------------------------------------------------
    def info(self, key: str) -> Dict[str, object]:
        clock = self._clocks.get(key)
        if clock is None:
            return {"stopped_frames": 0, "waiting_seconds": 0.0, "counting": False}
        return {
            "stopped_frames": clock.stopped_frames,
            "waiting_seconds": clock.waiting_seconds,
            "counting": clock.counting,
        }

    # ------------------------------------------------------------------
    def remove(self, key: str) -> None:
        self._clocks.pop(key, None)

    # ------------------------------------------------------------------
    def clear(self) -> None:
        self._clocks.clear()

    # ------------------------------------------------------------------
    @staticmethod
    def is_stopped(movement: float, threshold: float) -> bool:
        """Pure helper: is a movement small enough to count as stopped?"""
        return movement < threshold


def movement_between(x1: float, y1: float, x2: float, y2: float) -> float:
    """Euclidean movement between two frame centers."""
    return math.hypot(x2 - x1, y2 - y1)