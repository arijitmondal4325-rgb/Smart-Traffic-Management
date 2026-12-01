"""Vehicle registry: maintains one track per detected vehicle.

Responsibilities
----------------
* Add every detection to a per-direction registry.
* Use the tracker's ID when available; otherwise match detections to nearby
  previous tracks (nearest-center fallback) so vehicles without IDs are still
  not double-counted.
* Drive the waiting-time estimator and expose aggregate numbers for the state
  representation: current vehicles, waiting vehicles, total / average / maximum
  waiting time, total unique vehicles seen, and vehicles that left the frame
  (throughput estimator).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from config import LOST_FRAME_TIMEOUT, MOVEMENT_THRESHOLD_PX, WAITING_THRESHOLD_FRAMES, PCU_FACTORS
from traffic.state import DirectionState
from vision.detector import Detection
from vision.waiting_time import WaitingTimeEstimator


@dataclass
class Track:
    key: str
    direction: str
    cx: float = 0.0
    cy: float = 0.0
    class_name: str = "car"
    last_seen: int = 0
    waiting_seconds: float = 0.0
    counting: bool = False
    has_exited: bool = False
    is_emergency: bool = False


class VehicleRegistry:
    """Per-direction track store."""

    def __init__(
        self,
        direction: str,
        movement_threshold: float = MOVEMENT_THRESHOLD_PX,
        stopped_frames_required: int = WAITING_THRESHOLD_FRAMES,
        lost_timeout: int = LOST_FRAME_TIMEOUT,
        fallback_match_dist: float = 90.0,
    ) -> None:
        self.direction = direction
        self.estimator = WaitingTimeEstimator(
            movement_threshold_px=movement_threshold,
            stopped_frames_required=stopped_frames_required,
        )
        self.lost_timeout = int(lost_timeout)
        self.fallback_match_dist = float(fallback_match_dist)
        self.tracks: Dict[str, Track] = {}
        self.ever_seen = set()          # unique vehicles, avoids double counting
        self.exited_count = 0           # vehicles that left the frame (throughput)
        self._next_fallback_id = 0

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.tracks.clear()
        self.ever_seen.clear()
        self.exited_count = 0
        self.estimator.clear()

    # ------------------------------------------------------------------
    def _assign_key(self, det: Detection) -> str:
        """Return the registry key for a detection, creating one if needed."""
        if det.track_id is not None:
            return f"id{det.track_id}"

        # Fallback matching for IDs that the tracker did not provide yet.
        best_key, best_dist = None, self.fallback_match_dist
        for key, t in self.tracks.items():
            if t.has_exited:
                continue
            dist = ((t.cx - det.cx) ** 2 + (t.cy - det.cy) ** 2) ** 0.5
            if dist < best_dist and t.class_name == det.class_name:
                best_key, best_dist = key, dist
        if best_key is not None:
            return best_key

        self._next_fallback_id += 1
        return f"fb{self._next_fallback_id}"

    # ------------------------------------------------------------------
    def update(
        self,
        detections: List[Detection],
        frame_index: int,
        fps: float = 0.0,
    ) -> None:
        """Feed one frame of detections into the registry."""
        for det in detections:
            key = self._assign_key(det)
            track = self.tracks.get(key)
            if track is None:
                track = Track(key=key, direction=self.direction, class_name=det.class_name)
                self.tracks[key] = track
            track.cx = det.cx
            track.cy = det.cy
            track.last_seen = frame_index
            track.waiting_seconds = self.estimator.observe(key, det.cx, det.cy, fps)
            track.counting = self.estimator.info(key)["counting"]
            track.has_exited = False
            track.is_emergency = det.is_emergency
            self.ever_seen.add(key)

        # Forget tracks that disappeared from the video.
        for key in [k for k, t in self.tracks.items() if frame_index - t.last_seen > self.lost_timeout]:
            self.tracks[key].has_exited = True
            self.exited_count += 1
            self.estimator.remove(key)
        self.tracks = {k: t for k, t in self.tracks.items() if not t.has_exited}

    # ------------------------------------------------------------------
    # Aggregates
    # ------------------------------------------------------------------
    @property
    def vehicle_count(self) -> int:
        return len(self.tracks)

    @property
    def waiting_vehicle_count(self) -> int:
        return sum(1 for t in self.tracks.values() if t.counting)

    @property
    def total_waiting_time(self) -> float:
        """Seconds of currently-waiting vehicles (queue waiting)."""
        return sum(t.waiting_seconds for t in self.tracks.values() if t.counting)

    @property
    def historical_total_waiting_time(self) -> float:
        """Total waiting ever accumulated by vehicles still in frame."""
        return sum(t.waiting_seconds for t in self.tracks.values())

    @property
    def average_waiting_time(self) -> float:
        n = self.waiting_vehicle_count
        if n == 0:
            return 0.0
        return self.total_waiting_time / n

    # ------------------------------------------------------------------
    # PCU (Passenger Car Unit) aggregates
    # ------------------------------------------------------------------
    @property
    def pcu_count(self) -> float:
        """Total PCU of currently tracked vehicles."""
        return sum(PCU_FACTORS.get(t.class_name, 1.0) for t in self.tracks.values())

    @property
    def waiting_pcu_count(self) -> float:
        """PCU of currently waiting vehicles."""
        return sum(PCU_FACTORS.get(t.class_name, 1.0) for t in self.tracks.values() if t.counting)

    @property
    def max_waiting_time(self) -> float:
        if not self.tracks:
            return 0.0
        return max(t.waiting_seconds for t in self.tracks.values())

    @property
    def average_waiting_time(self) -> float:
        n = self.waiting_vehicle_count
        if n == 0:
            return 0.0
        return self.total_waiting_time / n

    @property
    def unique_vehicles_seen(self) -> int:
        return len(self.ever_seen)

    # ------------------------------------------------------------------
    @property
    def emergency_vehicle(self) -> bool:
        """Return True if any tracked vehicle in this direction is marked as emergency."""
        return any(t.is_emergency for t in self.tracks.values())

    # ------------------------------------------------------------------
    def to_direction_state(self, signal: str, offline: bool = False) -> DirectionState:
        return DirectionState(
            direction=self.direction,
            vehicle_count=float(self.vehicle_count),
            waiting_vehicle_count=float(self.waiting_vehicle_count),
            total_waiting_time=float(self.total_waiting_time),
            average_waiting_time=float(self.average_waiting_time),
            max_waiting_time=float(self.max_waiting_time),
            pcu_count=float(self.pcu_count),
            waiting_pcu_count=float(self.waiting_pcu_count),
            signal=signal,
            offline=offline,
        )

    # ------------------------------------------------------------------
    def summary(self) -> Dict[str, object]:
        return {
            "direction": self.direction,
            "vehicles": self.vehicle_count,
            "waiting": self.waiting_vehicle_count,
            "pcu": round(self.pcu_count, 1),
            "waiting_pcu": round(self.waiting_pcu_count, 1),
            "total_waiting_s": round(self.total_waiting_time, 2),
            "avg_waiting_s": round(self.average_waiting_time, 2),
            "max_waiting_s": round(self.max_waiting_time, 2),
            "unique_seen": self.unique_vehicles_seen,
            "exited": self.exited_count,
        }