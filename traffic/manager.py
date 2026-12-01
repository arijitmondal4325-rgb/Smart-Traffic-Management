"""TrafficManager - orchestrates the whole inference pipeline.

Pipeline per processing tick::

    four frames -> YOLO detect + track -> per-direction registries (queues /
    waiting time) -> TrafficState vector -> DQN action -> safety shield ->
    signal controller update -> history snapshot

The manager can run inside a background thread so the Streamlit dashboard stays
responsive. It is a normal class (no Streamlit dependency) and can also be
driven step-by-step for headless testing.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import config as CFG
from traffic.phases import PHASE_AXIS, all_direction_signals
from traffic.signal_controller import SignalController
from traffic.state import TrafficState
from safety.safety_shield import SafetyShield
from vision.detector import VehicleDetector, Detection
from vision.tracker import VehicleRegistry
from vision.video_input import CameraManager


class TrafficManager:
    """Real-time inference pipeline over the four directional videos."""

    def __init__(
        self,
        model_path=None,
        video_paths: Optional[Dict[str, Optional[str]]] = None,
        policy_mode: str = "auto",
        history_limit: int = 1200,
    ) -> None:
        self.lock = threading.RLock()
        self.history_limit = int(history_limit)

        # Vision
        self._video_paths = dict(video_paths or CFG.resolve_video_paths())
        self.cameras = CameraManager(self._video_paths)
        self.detectors = {
            d: VehicleDetector(
                model_path=model_path or CFG.YOLO_MODEL_PATH,
                confidence=CFG.YOLO_CONFIDENCE,
                iou=CFG.YOLO_IOU,
                imgsz=CFG.YOLO_IMGSZ,
                device=CFG.YOLO_DEVICE,
            )
            for d in CFG.DIRECTIONS
        }
        self.registries = {d: VehicleRegistry(direction=d) for d in CFG.DIRECTIONS}

        # Signal + safety
        self.controller = self._make_controller()
        self.shield = SafetyShield(self.controller)

        # Agent (loaded lazily by load_agent)
        self.agent = None
        self.agent_loaded = False
        self.agent_error: Optional[str] = None
        if model_path is not None:
            self.load_agent(model_path)

        self.policy_mode = policy_mode  # "auto" | "rl" | "fixed"
        if self.policy_mode == "fixed":
            self.controller.auto_green_duration = CFG.FIXED_GREEN_DURATION

        # Runtime
        self.running = False
        self.paused = False
        self._stop_requested = False
        self._worker: Optional[threading.Thread] = None

        self.label = "observer"           # what actually drove the signal
        self.last_decisions: deque = deque(maxlen=30)
        self._last_frames: Dict[str, Optional[np.ndarray]] = {d: None for d in CFG.DIRECTIONS}
        # Emergency vehicle tracking: count consecutive frames with emergency detection per direction
        self._emergency_vehicle_frames: Dict[str, int] = {d: 0 for d in CFG.DIRECTIONS}

        self._reset_history()

    # ==================================================================
    # Construction helpers
    # ==================================================================
    @staticmethod
    def _make_controller() -> SignalController:
        return SignalController(
            min_green=CFG.MIN_GREEN_DURATION,
            max_green=CFG.MAX_GREEN_DURATION,
            yellow_duration=CFG.YELLOW_DURATION,
            all_red_duration=CFG.ALL_RED_DURATION,
        )

    def _reset_history(self) -> None:
        self.history: deque = deque(maxlen=self.history_limit)
        self._tick_count = 0
        self._sim_time = 0.0

    def _reset_pipeline(self) -> None:
        with self.lock:
            self.cameras.close()
            self.cameras = CameraManager(self._video_paths)
            self.registries = {d: VehicleRegistry(direction=d) for d in CFG.DIRECTIONS}
            self.controller = self._make_controller()
            self.shield = SafetyShield(self.controller)
            self._reset_history()
            if self.policy_mode == "fixed":
                self.controller.auto_green_duration = CFG.FIXED_GREEN_DURATION

    # ==================================================================
    # Agent and configuration
    # ==================================================================
    def load_agent(self, model_path) -> None:
        try:
            from agent.dqn_agent import DQNAgent

            agent = DQNAgent()
            agent.load(model_path)
            with self.lock:
                self.agent = agent
                self.agent_loaded = True
                self.agent_error = None
        except Exception as exc:  # never crash the pipeline if the model is bad
            with self.lock:
                self.agent = None
                self.agent_loaded = False
                self.agent_error = str(exc)

    def reconfigure(self, video_paths: Optional[Dict[str, Optional[str]]] = None) -> None:
        """Point at new videos (e.g. after uploads). Stops any running worker."""
        self.stop()
        if video_paths is not None:
            self._video_paths = dict(video_paths)
        self._reset_pipeline()

    def set_policy_mode(self, mode: str) -> None:
        self.policy_mode = mode
        with self.lock:
            if mode == "fixed":
                self.controller.auto_green_duration = CFG.FIXED_GREEN_DURATION
            else:
                self.controller.auto_green_duration = None

    # ==================================================================
    # Worker lifecycle
    # ==================================================================
    def start(self) -> None:
        if self.running:
            return
        self._reset_pipeline()
        
        # Read initial frame for ALL directions so red signals have a preview
        initial_frames = self.cameras.read_frames()  # read all
        for d in CFG.DIRECTIONS:
            frame = initial_frames.get(d)
            if frame is not None:
                try:
                    detections, annotated = self.detectors[d].track(frame)
                    self._last_frames[d] = annotated
                    self.registries[d].update(detections, 0, fps=self.cameras.videos[d].fps)
                except Exception:
                    self._last_frames[d] = frame  # fallback: raw frame
            else:
                self._last_frames[d] = None

        with self.lock:
            self.running = True
            self.paused = False
            self._stop_requested = False
        self._worker = threading.Thread(target=self._run, daemon=True, name="traffic-manager")
        self._worker.start()

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def stop(self) -> None:
        with self.lock:
            self._stop_requested = True
        if self._worker is not None:
            self._worker.join(timeout=12)
        with self.lock:
            self.running = False
            self.paused = False

    # ==================================================================
    # Main loop
    # ==================================================================
    def _run(self) -> None:
        target_dt = 1.0 / CFG.TARGET_FPS
        try:
            while not self._stop_requested:
                if self.paused:
                    time.sleep(0.05)
                    continue
                t0 = time.perf_counter()
                try:
                    self.step_once()
                except Exception as exc:  # log and keep the loop alive
                    self.agent_error = f"processing error: {exc}"
                # Stop when all *active* (uploaded) videos have finished
                if self.cameras.active_finished or not self.cameras.any_available:
                    if self.cameras.active_finished:
                        self.label = "finished"
                    break
                elapsed = time.perf_counter() - t0
                time.sleep(max(0.0, target_dt - elapsed))
        finally:
            with self.lock:
                self.running = False
                self.paused = False

    # ==================================================================
    # Processing tick (also callable manually)
    # ==================================================================
    def step_once(self) -> None:
        # Get current signals to determine which directions have green
        signals = all_direction_signals(self.controller.state)
        active_dirs = [d for d in CFG.DIRECTIONS if signals[d] == "GREEN"]

        # Read frames only for green-signal directions; red directions pause
        frames = self.cameras.read_frames(active_dirs)

        # Per-direction detections + annotated frames.
        for d in CFG.DIRECTIONS:
            frame = frames.get(d)
            video = self.cameras.videos[d]
            finished = video.ok and video.frames_read >= video.frame_count
            is_green = d in active_dirs

            if frame is None and not finished:
                if is_green:
                    # Green but no frame yet
                    continue
                else:
                    # Red signal - paused, keep last annotated frame
                    continue

            if frame is None and finished:
                # Video finished - keep last annotated frame
                continue

            try:
                detections, annotated = self.detectors[d].track(frame)
            except Exception as exc:
                self.agent_error = f"{d} camera error: {exc}"
                continue
            self._last_frames[d] = annotated
            # Update registry with detections (waiting time uses fps from video)
            self.registries[d].update(detections, self._tick_count, fps=video.fps)

        # Build the state, decide, and advance the controller.
        self._publish_state()

    def _publish_state(self) -> None:
        """Build, store and expose the state + decision for this tick."""
        with self.lock:
            self._tick_count += 1
            dt = 1.0 / CFG.TARGET_FPS

            # Signals follow the controller's current phase.
            signals = all_direction_signals(self.controller.state)
            data = {}
            for d in CFG.DIRECTIONS:
                reg = self.registries[d]
                offline = not self.cameras.videos[d].ok
                state_dir = reg.to_direction_state(signal=signals[d], offline=offline)
                data[d] = {
                    "vehicle_count": state_dir.vehicle_count,
                    "waiting_vehicle_count": state_dir.waiting_vehicle_count,
                    "total_waiting_time": state_dir.total_waiting_time,
                    "average_waiting_time": state_dir.average_waiting_time,
                    "max_waiting_time": state_dir.max_waiting_time,
                    "signal": signals[d],
                    "offline": offline,
                }

            state = TrafficState.build(
                direction_data=data,
                active_green=self.controller.active_green,
                phase_state=self.controller.state,
                phase_elapsed=self.controller.state_elapsed,
            )
            self._sim_time += dt

            # ---- Decide -------------------------------------------------
            action, q_values, decision = self._make_decision(state)

            # ---- Controller advances time (may act on queued switch) ----
            switches_before = self.controller.switch_count
            self.controller.update(dt)
            switched = self.controller.switch_count > switches_before

            # ---- Record -------------------------------------------------
            waiting_by_dir = {d: float(data[d]["total_waiting_time"]) for d in CFG.DIRECTIONS}
            self._record_tick(state, decision, q_values, switched, waiting_by_dir)

    # ------------------------------------------------------------------
    def _make_decision(self, state: TrafficState):
        q_values = None
        action = 0
        mode = self.policy_mode
        if mode == "auto":
            mode = "rl" if self.agent_loaded else "fixed"

        if mode == "rl" and self.agent is not None:
            action, q_values = self.agent.predict(state.to_vector())
            self.label = "RL (DQN)"
        else:
            action = 0
            q_values = None
            self.label = f"fixed-time ({CFG.FIXED_GREEN_DURATION:.0f}s)"

        waiting_by_dir = {d: float(state.directions[d].total_waiting_time) for d in CFG.DIRECTIONS}
        # Collect emergency vehicle detections from registries
        emergency_by_dir = {}
        for d in CFG.DIRECTIONS:
            reg = self.registries[d]
            # Check if any tracked vehicle in this direction is marked as emergency
            has_emergency = getattr(reg, 'emergency_vehicle', False)
            emergency_by_dir[d] = 1 if has_emergency else 0
        decision = self.shield.decide(action, waiting_by_dir, q_values=q_values,
                                      emergency_by_dir=emergency_by_dir)
        return action, q_values, decision

    # ------------------------------------------------------------------
    def _record_tick(self, state, decision, q_values, switched, waiting_by_dir) -> None:
        tick = {
            "time": round(self._sim_time, 2),
            "phase_state": self.controller.state,
            "active_green": "NS" if self.controller.active_green == 0 else "EW",
            "signals": all_direction_signals(self.controller.state),
            "vehicle_count": {d: int(state.directions[d].vehicle_count) for d in CFG.DIRECTIONS},
            "waiting_count": {d: int(state.directions[d].waiting_vehicle_count) for d in CFG.DIRECTIONS},
            "total_waiting": {d: round(float(state.directions[d].total_waiting_time), 2) for d in CFG.DIRECTIONS},
            "max_waiting": {d: round(float(state.directions[d].max_waiting_time), 2) for d in CFG.DIRECTIONS},
        }
        self.history.append(tick)

        decision_info = {
            "time": round(self._sim_time, 2),
            "raw_action": decision.raw_action,
            "action_name": self._action_name(decision.raw_action),
            "q_values": [round(float(v), 4) for v in decision.q_values] if decision.q_values is not None else None,
            "target_axis": "NS" if decision.target_axis == 0 else ("EW" if decision.target_axis == 1 else None),
            "final_axis": "NS" if decision.final_axis == 0 else ("EW" if decision.final_axis == 1 else None),
            "approved": decision.approved,
            "modified": decision.modified,
            "reason": decision.reason,
            "controller": decision.controller_result.reason if decision.controller_result else "",
            "active_green": "NS" if self.controller.active_green == 0 else "EW",
            "phase_state": self.controller.state,
            "phase_elapsed": round(self.controller.state_elapsed, 2),
            "next_green": self.controller.next_green_axis,
            "switched": switched,
            "policy": self.label,
            "waiting_by_dir": {d: round(waiting_by_dir[d], 2) for d in CFG.DIRECTIONS},
        }
        self.last_decisions.append(decision_info)

    @staticmethod
    def _action_name(action: int) -> str:
        return {0: "KEEP", 1: "SWITCH", 2: "NS_GREEN", 3: "EW_GREEN"}.get(action, "?")

    # ==================================================================
    # Dashboard snapshot
    # ==================================================================
    def get_dashboard_snapshot(self) -> Dict[str, object]:
        """Thread-safe read used by the Streamlit UI."""
        with self.lock:
            latest = self.last_decisions[-1] if self.last_decisions else None
            signals = all_direction_signals(self.controller.state)

            per_dir = {}
            for d in CFG.DIRECTIONS:
                reg = self.registries[d]
                offline = not self.cameras.videos[d].ok
                is_green = signals[d] == "GREEN"
                per_dir[d] = {
                    "offline": offline,
                    "paused": not is_green and not offline,  # red signal = paused
                    "vehicle_count": reg.vehicle_count,
                    "pcu_count": round(reg.pcu_count, 1),
                    "waiting_vehicle_count": reg.waiting_vehicle_count,
                    "waiting_pcu_count": round(reg.waiting_pcu_count, 1),
                    "total_waiting_time": round(reg.total_waiting_time, 2),
                    "average_waiting_time": round(reg.average_waiting_time, 2),
                    "max_waiting_time": round(reg.max_waiting_time, 2),
                    "unique_vehicles_seen": reg.unique_vehicles_seen,
                    "exited": reg.exited_count,
                    "signal": signals[d],
                }

            return {
                "running": self.running,
                "paused": self.paused,
                "policy": self.label,
                "policy_mode": self.policy_mode,
                "agent_loaded": self.agent_loaded,
                "agent_error": self.agent_error,
                "frames": {
                    d: None if self._last_frames[d] is None else self._last_frames[d].copy()
                    for d in CFG.DIRECTIONS
                },
                "cameras": self.cameras.info(),
                "controller": self.controller.snapshot(),
                "env_state": {
                    "active_green": "NS" if self.controller.active_green == 0 else "EW",
                    "phase_elapsed": round(self.controller.state_elapsed, 2),
                },
                "per_direction": per_dir,
                "last_decision": latest,
                "sim_time": round(self._sim_time, 2),
                "ticks": self._tick_count,
                "all_finished": self.cameras.all_finished,
                "active_finished": self.cameras.active_finished,
            }

    def get_history(self) -> List[Dict[str, object]]:
        with self.lock:
            return list(self.history)