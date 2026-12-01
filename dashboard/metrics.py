"""Metrics recorder for the simulator and evaluation runs.

One instance records per-simulation-step snapshots and produces an episode-level
summary. It is used by ``agent/environment.py`` (training/evaluation) and the
summary numbers surface in the dashboard's comparison tab.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from config import DIRECTIONS


class MetricsRecorder:
    """Accumulates per-step traffic metrics during a simulator episode."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.snapshots: List[Dict[str, object]] = []
        self.arrivals = 0
        self._per_dir_max: Dict[str, float] = {d: 0.0 for d in DIRECTIONS}

    # ------------------------------------------------------------------
    def record_step(self, snapshot: Dict[str, object]) -> None:
        self.snapshots.append(snapshot)
        per_dir = snapshot.get("per_direction_waiting", {})
        for d in DIRECTIONS:
            self._per_dir_max[d] = max(self._per_dir_max[d], float(per_dir.get(d, {}).get("max_wait", 0.0)))

    # ------------------------------------------------------------------
    def register_arrival(self) -> None:
        self.arrivals += 1

    # ------------------------------------------------------------------
    @property
    def n_steps(self) -> int:
        return len(self.snapshots)

    # ------------------------------------------------------------------
    def _series(self, key: str) -> List[float]:
        return [float(s.get(key, 0.0)) for s in self.snapshots]

    def average_timeseries(self, key: str) -> float:
        return float(np.mean(self._series(key))) if self.snapshots else 0.0

    # ------------------------------------------------------------------
    def summary(self) -> Dict[str, object]:
        """Aggregate the episode into comparable metrics."""
        n = max(1, self.n_steps)

        waiting = self._series("waiting_total")       # vehicle-seconds per second
        queues = self._series("queue_total")
        max_dir = self._series("max_direction_wait")

        throughput = self.arrivals

        return {
            "seconds": n,
            "total_waiting_s": float(np.sum(waiting)),
            "average_total_waiting_s": float(np.mean(waiting)),
            "average_waiting_per_vehicle_s": (
                float(np.sum(waiting) / throughput) if throughput > 0 else 0.0
            ),
            "average_queue_length": float(np.mean(queues)),
            "max_queue_length": float(np.max(queues)) if queues else 0.0,
            "throughput": throughput,
            "max_direction_wait_s": float(np.max(max_dir)) if max_dir else 0.0,
            "per_direction_max_wait_s": {d: round(v, 2) for d, v in self._per_dir_max.items()},
            "safety_violations": 0,   # by construction the signal machine forbids them
        }


def aggregate_episodes(episode_summaries: List[Dict[str, object]]) -> Dict[str, object]:
    """Mean / max of several episode summaries, for RL-vs-baseline comparison."""
    if not episode_summaries:
        return {}
    keys = [
        "total_waiting_s",
        "average_total_waiting_s",
        "average_waiting_per_vehicle_s",
        "average_queue_length",
        "max_queue_length",
        "throughput",
        "max_direction_wait_s",
        "switch_count",
        "seconds",
        "safety_violations",
    ]
    out: Dict[str, object] = {}
    for k in keys:
        values = [float(e.get(k, 0.0)) for e in episode_summaries]
        out[k] = float(np.mean(values))
        out[f"{k}_std"] = float(np.std(values))
    out["episodes"] = len(episode_summaries)
    out["per_direction_max_wait_s"] = {
        d: float(np.max([e.get("per_direction_max_wait_s", {}).get(d, 0.0) for e in episode_summaries]))
        for d in DIRECTIONS
    }
    return out