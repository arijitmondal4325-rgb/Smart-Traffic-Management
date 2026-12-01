"""Structured traffic state shared by the vision pipeline and the RL agent.

Both producers (recorded-video analysis and the SUMO environment) fill the same
:class:`TrafficState` object, so the RL agent always receives the same vector
regardless of where the data comes from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from config import (
    AXIS_EW,
    AXIS_NS,
    DIRECTIONS,
    MAX_GREEN_DURATION,
    STATE_DIR_FEATURES,
    STATE_FEATURE_SCALES,
)


@dataclass
class DirectionState:
    """All per-direction information describing current demand."""

    direction: str
    vehicle_count: float = 0.0          # vehicles currently present/visible
    waiting_vehicle_count: float = 0.0  # queued / stopped vehicles
    total_waiting_time: float = 0.0     # estimated seconds (sum over waiting vehicles)
    average_waiting_time: float = 0.0   # total_waiting_time / waiting count (0 if none)
    max_waiting_time: float = 0.0       # longest observed single waiting vehicle
    pcu_count: float = 0.0              # total Passenger Car Units
    waiting_pcu_count: float = 0.0      # PCU of waiting vehicles
    signal: str = "RED"                 # RED / YELLOW / GREEN
    offline: bool = False               # True when no camera/video for this direction


@dataclass
class TrafficState:
    """Aggregate state for the whole junction, plus signal context."""

    directions: Dict[str, DirectionState] = field(default_factory=dict)
    active_green: int = AXIS_NS             # AXIS_NS (0) or AXIS_EW (1)
    phase_state: str = "NS_GREEN"
    phase_elapsed: float = 0.0              # seconds since the current state began
    phase_elapsed_norm: float = 0.0         # phase_elapsed / MAX_GREEN_DURATION (0..1)

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        if not self.directions:
            self.directions = {
                d: DirectionState(direction=d) for d in DIRECTIONS
            }

    # ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        direction_data: Dict[str, Dict[str, float]],
        active_green: int,
        phase_state: str,
        phase_elapsed: float,
    ) -> "TrafficState":
        """Create a state from raw per-direction dicts.

        ``direction_data`` keys: vehicle_count, waiting_vehicle_count,
        total_waiting_time, average_waiting_time, max_waiting_time, offline,
        pcu_count, waiting_pcu_count.
        """
        directions = {}
        for d in DIRECTIONS:
            raw = direction_data.get(d, {})
            wc = float(raw.get("waiting_vehicle_count", 0.0))
            tw = float(raw.get("total_waiting_time", 0.0))
            avg = float(raw.get("average_waiting_time", 0.0))
            if wc > 0 and avg == 0.0:
                avg = tw / wc
            directions[d] = DirectionState(
                direction=d,
                vehicle_count=float(raw.get("vehicle_count", 0.0)),
                waiting_vehicle_count=wc,
                total_waiting_time=tw,
                average_waiting_time=avg,
                max_waiting_time=float(raw.get("max_waiting_time", 0.0)),
                pcu_count=float(raw.get("pcu_count", 0.0)),
                waiting_pcu_count=float(raw.get("waiting_pcu_count", 0.0)),
                signal=str(raw.get("signal", "RED")),
                offline=bool(raw.get("offline", False)),
            )
        norm = min(1.0, phase_elapsed / max(1.0, MAX_GREEN_DURATION)) if phase_elapsed >= 0 else 0.0
        return cls(
            directions=directions,
            active_green=active_green,
            phase_state=phase_state,
            phase_elapsed=float(phase_elapsed),
            phase_elapsed_norm=float(norm),
        )

    # ------------------------------------------------------------------
    def per_direction_features(self, direction: str) -> List[float]:
        ds = self.directions[direction]
        return [
            ds.vehicle_count,
            ds.waiting_vehicle_count,
            ds.total_waiting_time,
            ds.max_waiting_time,
        ]

    # ------------------------------------------------------------------
    def to_vector(self, scaled: bool = True) -> np.ndarray:
        """Flatten into the fixed RL state vector.

        Layout: [N_count, N_queue, N_wait, N_max,  S_count, ..., E..., W...,
                 active_green, phase_elapsed_norm]  -> length 18.
        """
        vec: List[float] = []
        for d in DIRECTIONS:
            features = self.per_direction_features(d)
            for feat, value in zip(STATE_DIR_FEATURES, features):
                if scaled:
                    value = value * STATE_FEATURE_SCALES[feat]
                vec.append(float(value))
        vec.append(float(self.active_green))
        vec.append(float(self.phase_elapsed_norm))
        return np.asarray(vec, dtype=np.float32)

    # ------------------------------------------------------------------
    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "TrafficState":
        """Inverse of :meth:`to_vector` (mainly for debugging/replay)."""
        arr = np.asarray(vec, dtype=np.float32)
        data = {}
        for i, d in enumerate(DIRECTIONS):
            base = i * len(STATE_DIR_FEATURES)
            count, queue, total, mx = arr[base], arr[base + 1], arr[base + 2], arr[base + 3]
            # Un-scale seconds so the values are human-readable again.
            total = total / STATE_FEATURE_SCALES["total_waiting_time"]
            mx = mx / STATE_FEATURE_SCALES["max_waiting_time"]
            data[d] = {
                "vehicle_count": float(count),
                "waiting_vehicle_count": float(queue),
                "total_waiting_time": float(total),
                "max_waiting_time": float(mx),
            }
        active = int(round(float(arr[-2])))
        elapsed_norm = float(arr[-1])
        return cls.build(
            direction_data=data,
            active_green=active,
            phase_state="NS_GREEN" if active == AXIS_NS else "EW_GREEN",
            phase_elapsed=elapsed_norm * MAX_GREEN_DURATION,
        )

    # ------------------------------------------------------------------
    def summary(self) -> Dict[str, object]:
        """Human-readable snapshot used by the dashboard."""
        return {
            "active_green_axis": "NS" if self.active_green == AXIS_NS else "EW",
            "phase_state": self.phase_state,
            "phase_elapsed_s": round(self.phase_elapsed, 2),
            "directions": {
                d: {
                    "signal": ds.signal,
                    "vehicle_count": ds.vehicle_count,
                    "waiting_vehicle_count": ds.waiting_vehicle_count,
                    "pcu_count": round(ds.pcu_count, 1),
                    "waiting_pcu_count": round(ds.waiting_pcu_count, 1),
                    "total_waiting_time": round(ds.total_waiting_time, 2),
                    "average_waiting_time": round(ds.average_waiting_time, 2),
                    "max_waiting_time": round(ds.max_waiting_time, 2),
                    "offline": ds.offline,
                }
                for d, ds in self.directions.items()
            },
        }