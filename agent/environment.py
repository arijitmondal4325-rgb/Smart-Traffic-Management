"""SUMO-based Reinforcement Learning environment.

This environment is the **training side** of the project. It simulates the same
junction the videos describe (see ``junction.net.xml``) and exposes exactly the
same state vector the vision pipeline produces, so a model trained here can be
deployed on the recorded-video controller.

Simulation and real-video inference are deliberately separate:

* Training  -> this SUMO environment (ground truth, counterfactuals available).
* Inference -> ``traffic/manager.py`` maps video-derived state to the same vector
               and runs the trained model greedily through the safety layer.

The environment drives SUMO's traffic light through a :class:`SignalController`,
which enforces minimum green, maximum green and yellow transitions. The agent
never touches SUMO phases directly.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

import traci

from config import (
    DECISION_INTERVAL,
    INCOMING_EDGES,
    MAX_GREEN_DURATION,
    MAX_STEPS_PER_EPISODE,
    MIN_GREEN_DURATION,
    REWARD_FAIRNESS,
    REWARD_QUEUE,
    REWARD_STARVATION,
    REWARD_SWITCH,
    REWARD_WAIT,
    SUMO_BINARY,
    SUMO_CONFIG,
    SUMO_PHASE_INDEX,
    SUMO_TRAFFIC_LIGHT_ID,
    TRAFFIC_EDGES,
    YELLOW_DURATION,
)
from traffic.signal_controller import SignalController
from traffic.state import TrafficState
from dashboard.metrics import MetricsRecorder


class SumoTrafficEnvironment:
    """Gym-style DQN environment backed by SUMO/TraCI."""

    def __init__(
        self,
        decision_interval: int = DECISION_INTERVAL,
        max_steps: int = MAX_STEPS_PER_EPISODE,
        min_green: float = MIN_GREEN_DURATION,
        max_green: float = MAX_GREEN_DURATION,
        yellow: float = YELLOW_DURATION,
        sumo_binary: str = SUMO_BINARY,
        sumo_config=SUMO_CONFIG,
        traffic_light_id: str = SUMO_TRAFFIC_LIGHT_ID,
        collect_metrics: bool = True,
    ) -> None:
        self.sumo_binary = sumo_binary
        self.sumo_config = str(sumo_config)
        self.traffic_light_id = traffic_light_id

        self.decision_interval = int(decision_interval)
        self.max_steps = int(max_steps)
        self.min_green = float(min_green)
        self.max_green = float(max_green)
        self.yellow = float(yellow)
        self.collect_metrics = bool(collect_metrics)

        # The controller decides *when* SUMO phases may change.
        self.controller = SignalController(
            min_green=min_green,
            max_green=max_green,
            yellow_duration=yellow,
            start_axis=0,
        )

        self.step_count = 0
        self.recorder: Optional[MetricsRecorder] = None
        self._seen_ids = set()
        self._episode_metrics: List[Dict[str, object]] = []

    # ==================================================================
    # Lifecycle
    # ==================================================================
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        try:
            traci.close()
        except Exception:
            pass

        if seed is not None:
            np.random.seed(seed)

        traci.start([self.sumo_binary, "-c", self.sumo_config])
        traci.simulationStep()

        self.controller.reset(start_axis=0)
        self.step_count = 0
        self._seen_ids = set()
        if self.collect_metrics:
            self.recorder = MetricsRecorder()

        self._sync_sumo_phase()
        return self.get_state()

    def close(self) -> None:
        try:
            traci.close()
        except Exception:
            pass

    # ==================================================================
    # Environment protocol
    # ==================================================================
    def step(self, action: int):
        """Apply one decision for ``decision_interval`` simulated seconds."""
        switches_before = self.controller.switch_count

        # Translate the DQN action into a plain switch request.
        self._apply_action(action)

        interval_waiting = 0.0
        interval_queue = 0.0

        for _ in range(self.decision_interval):
            self.controller.update(1.0)
            self._sync_sumo_phase()
            traci.simulationStep()

            self.step_count += 1
            self._update_throughput()

            if self.collect_metrics and self.recorder is not None:
                self.recorder.record_step(self._current_metrics_snapshot())

            interval_waiting += self._edge_waiting_total()
            interval_queue += self._queue_total()

            if self.step_count >= self.max_steps:
                break

        switched = self.controller.switch_count - switches_before > 0

        next_state = self.get_state()
        reward = self._reward(interval_waiting, interval_queue, switched)
        done = self.step_count >= self.max_steps
        info = {"switched": switched, "interval_waiting": interval_waiting}

        return next_state, reward, done, info

    # ==================================================================
    # State
    # ==================================================================
    def get_state(self) -> np.ndarray:
        """Build the same 18-feature vector used by the vision pipeline."""
        data: Dict[str, Dict[str, float]] = {}
        for direction, edge in TRAFFIC_EDGES.items():
            ids = traci.edge.getLastStepVehicleIDs(edge)
            count = float(len(ids))
            stopped = 0.0
            total_wait = float(traci.edge.getWaitingTime(edge))
            max_wait = 0.0
            for vid in ids:
                speed = traci.vehicle.getSpeed(vid)
                if speed < 0.1:
                    stopped += 1
                max_wait = max(max_wait, float(traci.vehicle.getWaitingTime(vid)))
            data[direction] = {
                "vehicle_count": count,
                "waiting_vehicle_count": stopped,
                "total_waiting_time": total_wait,
                "average_waiting_time": (total_wait / stopped) if stopped > 0 else 0.0,
                "max_waiting_time": max_wait,
            }
        state = TrafficState.build(
            direction_data=data,
            active_green=self.controller.active_green,
            phase_state=self.controller.state,
            phase_elapsed=self.controller.state_elapsed,
        )
        return state.to_vector()

    # ==================================================================
    # Internal helpers
    # ==================================================================
    def _apply_action(self, action: int) -> None:
        if action == 0:
            return
        axis = {1: None, 2: 0, 3: 1}.get(action)
        if action == 1:
            axis = 1 if self.controller.active_green == 0 else 0
        if axis is not None:
            self.controller.request_switch(axis)

    def _sync_sumo_phase(self) -> None:
        traci.trafficlight.setPhase(
            self.traffic_light_id,
            SUMO_PHASE_INDEX[self.controller.state],
        )

    def _update_throughput(self) -> None:
        current = set(traci.vehicle.getIDList())
        for vid in self._seen_ids - current:
            if self.recorder is not None:
                self.recorder.register_arrival()
        self._seen_ids = current

    def _edge_waiting_total(self) -> float:
        return float(sum(traci.edge.getWaitingTime(e) for e in INCOMING_EDGES))

    def _queue_total(self) -> int:
        total = 0
        for edge in INCOMING_EDGES:
            for vid in traci.edge.getLastStepVehicleIDs(edge):
                if traci.vehicle.getSpeed(vid) < 0.1:
                    total += 1
        return total

    def _current_metrics_snapshot(self) -> Dict[str, object]:
        per_direction = {}
        max_dir_wait = 0.0
        for direction, edge in TRAFFIC_EDGES.items():
            ids = traci.edge.getLastStepVehicleIDs(edge)
            edge_wait = float(traci.edge.getWaitingTime(edge))
            mx = 0.0
            for vid in ids:
                mx = max(mx, float(traci.vehicle.getWaitingTime(vid)))
            per_direction[direction] = {"waiting": edge_wait, "max_wait": mx}
            max_dir_wait = max(max_dir_wait, mx)
        return {
            "waiting_total": self._edge_waiting_total(),
            "queue_total": self._queue_total(),
            "max_direction_wait": max_dir_wait,
            "per_direction_waiting": per_direction,
            "vehicle_total": len(traci.vehicle.getIDList()),
            "phase_state": self.controller.state,
            "active_green": self.controller.active_green,
        }

    # ==================================================================
    # Reward
    # ==================================================================
    def _reward(self, interval_waiting: float, interval_queue: float, switched: bool) -> float:
        # Bounded terms (per-second averages) so rewards scale with demand,
        # not with episode length.
        avg_wait_per_step = interval_waiting / float(max(1, self.decision_interval))
        avg_queue = interval_queue / float(max(1, self.decision_interval))

        component = (
            -REWARD_WAIT * avg_wait_per_step
            - REWARD_QUEUE * avg_queue
            - REWARD_SWITCH * float(switched)
        )

        # Fairness: penalise imbalance between direction waiting totals.
        waiting_by_dir = [d["waiting"] for d in self._current_metrics_snapshot()["per_direction_waiting"].values()]
        fairness = float(np.std(waiting_by_dir)) if waiting_by_dir else 0.0
        component -= REWARD_FAIRNESS * fairness

        # Starvation: extra penalty once anything waits past the limit.
        mx = self._current_metrics_snapshot()["max_direction_wait"]
        if mx > MAX_GREEN_DURATION:
            component -= REWARD_STARVATION * (mx - MAX_GREEN_DURATION)

        return float(component)

    # ==================================================================
    # Episode summary
    # ==================================================================
    def finish_episode(self) -> Dict[str, object]:
        """Aggregate recorder data into one summary dict (for evaluation)."""
        if self.recorder is None:
            return {}
        summary = self.recorder.summary()
        summary["sim_steps"] = self.step_count
        summary["switch_count"] = self.controller.switch_count
        summary["seconds"] = float(self.step_count)
        self._episode_metrics.append(summary)
        return summary