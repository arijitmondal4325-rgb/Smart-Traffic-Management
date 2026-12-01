"""Safety layer - security guard between decision makers and the signal.

The RL agent (and any other decision maker) only ever *requests* a switch to a
green axis. This module wraps :class:`SignalController` and:

1. Interprets the agent's action into a plain switch request.
2. Applies starvation prevention: if any direction has waited longer than the
   configured limit while not holding green, it forces that direction's green
   (the controller still enforces minimum green / yellow).
3. **Emergency vehicle override**: if an emergency vehicle (ambulance, fire truck)
   is detected, force green for its axis after a few frames of confirmation.
4. Never issues conflicting greens - the controller's state machine is the only
   authority over the actual phase.

The reward function optimises traffic (waiting, queues, fairness); the safety
layer enforces constraints (no conflicts, min/max green, yellow, starvation,
emergency priority).

These responsibilities are deliberately kept separate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from config import AXIS_EW, AXIS_NS, DIRECTIONS, MAX_ALLOWED_DIRECTION_WAIT, EMERGENCY_VEHICLE_FORCE_GREEN_AFTER
from traffic.signal_controller import RequestResult, SignalController


@dataclass
class ShieldDecision:
    """Explanable outcome of the decision-making + safety pipeline."""

    raw_action: int                  # action produced by the RL agent
    target_axis: Optional[int]       # axis requested after interpretation
    final_axis: Optional[int]        # axis actually requested to the controller
    q_values: Optional[list]         # Q-values for logging (may be None)
    approved: bool                   # True if the requested axis survived safety
    modified: bool                   # True if safety changed the request
    reason: str                      # human-readable explanation
    controller_result: Optional[RequestResult] = None


class SafetyShield:
    """Translate + validate a raw agent action before it reaches the controller."""

    def __init__(
        self,
        controller: SignalController,
        max_direction_wait: float = MAX_ALLOWED_DIRECTION_WAIT,
    ) -> None:
        self.controller = controller
        self.max_direction_wait = float(max_direction_wait)
        # Emergency vehicle tracking: count consecutive frames with emergency detection
        self._emergency_frame_counter: Dict[str, int] = {d: 0 for d in DIRECTIONS}

    # ------------------------------------------------------------------
    def _model_axis(self, action: int) -> Optional[int]:
        """Map the DQN action index to a requested axis.

        Actions: 0 = keep current, 1 = switch to the other axis,
                 2 = force NS green, 3 = force EW green.
        """
        if action == 0:
            return None
        if action == 1:
            other = AXIS_EW if self.controller.active_green == AXIS_NS else AXIS_NS
            return other
        if action == 2:
            return AXIS_NS
        if action == 3:
            return AXIS_EW
        return None

    # ------------------------------------------------------------------
    def _starved_axis(self, waiting_by_direction: Dict[str, float]) -> Optional[int]:
        """Axis that must be green for fairness (starvation prevention)."""
        if self.controller.is_switching or not self.controller.is_green:
            return None
        for direction in ("North", "South"):
            if waiting_by_direction.get(direction, 0.0) >= self.max_direction_wait:
                return AXIS_NS
        for direction in ("East", "West"):
            if waiting_by_direction.get(direction, 0.0) >= self.max_direction_wait:
                return AXIS_EW
        return None

    # ------------------------------------------------------------------
    def _update_emergency_detection(self, emergency_by_dir: Dict[str, int]) -> None:
        """Update emergency vehicle frame counters per direction.

        `emergency_by_dir` maps direction -> number of emergency vehicles detected
        in the current frame (0 or 1+, we just track presence).
        """
        for d in DIRECTIONS:
            if emergency_by_dir.get(d, 0) > 0:
                self._emergency_frame_counter[d] += 1
            else:
                # Reset counter if no emergency vehicle this frame
                if self._emergency_frame_counter[d] > 0:
                    self._emergency_frame_counter[d] = max(0, self._emergency_frame_counter[d] - 1)

    def _check_emergency_vehicle(self, emergency_by_dir: Dict[str, int]) -> bool:
        """Check if an emergency vehicle has been detected consistently.

        Returns True if emergency vehicle confirmed (frames >= threshold),
        and False otherwise. Also updates the internal counter.
        """
        self._update_emergency_detection(emergency_by_dir)
        # Confirm emergency if we've seen it for EMERGENCY_VEHICLE_FORCE_GREEN_AFTER frames
        for d in DIRECTIONS:
            if self._emergency_frame_counter[d] >= EMERGENCY_VEHICLE_FORCE_GREEN_AFTER:
                return True
        return False

    # ------------------------------------------------------------------
    def decide(
        self,
        action: int,
        waiting_by_direction: Optional[Dict[str, float]] = None,
        q_values: Optional[list] = None,
        emergency_by_dir: Optional[Dict[str, int]] = None,
    ) -> ShieldDecision:
        """Run one decision through the safety layer (without modifying time)."""

        waiting_by_direction = waiting_by_direction or {d: 0.0 for d in DIRECTIONS}
        q_values = list(q_values) if q_values is not None else None

        target_axis = self._model_axis(action)

        # ---------- EMERGENCY VEHICLE OVERRIDE ----------
        # Check for emergency vehicle BEFORE starvation check.
        # When no emergency is detected (emergency_by_dir is None), this block is skipped.
        emergency_confirmed = False
        if emergency_by_dir is not None:
            emergency_confirmed = self._check_emergency_vehicle(emergency_by_dir)

        if emergency_confirmed:
            # Find which direction has the emergency vehicle and force green for its axis
            for d in DIRECTIONS:
                if self._emergency_frame_counter.get(d, 0) >= EMERGENCY_VEHICLE_FORCE_GREEN_AFTER:
                    target_axis_for_emergency = AXIS_NS if d in ("North", "South") else AXIS_EW
                    break
            decision = ShieldDecision(
                raw_action=action,
                target_axis=target_axis_for_emergency,
                final_axis=target_axis_for_emergency,
                q_values=q_values,
                approved=True,
                modified=True,
                reason=(
                    f"emergency vehicle detected on {target_axis_for_emergency}"
                    f" axis - forcing green for emergency vehicle"
                ),
            )
            # Pass the emergency-requested axis to the controller (timing authority)
            decision.controller_result = self.controller.request_switch(target_axis_for_emergency)
            return decision

        # ---------- ORIGINAL STARVATION / AGENT LOGIC ----------
        starved = self._starved_axis(waiting_by_direction)

        # 1) Starvation overrides the agent's request.
        # Initialise decision first so every code path sets it.
        decision = ShieldDecision(
            raw_action=action,
            target_axis=target_axis,
            final_axis=target_axis if target_axis is not None else AXIS_NS,
            q_values=q_values,
            approved=True,
            modified=False,
            reason="",
        )

        if starved is not None and starved != self.controller.active_green:
            decision.final_axis = starved
            decision.modified = decision.target_axis != starved
            decision.reason = (
                f"starvation-prevention: a direction waited >= "
                f"{self.max_direction_wait:.0f}s; forcing {'NS' if starved == AXIS_NS else 'EW'} green"
            )
        elif target_axis is None and starved is None:
            decision.reason = "agent chose to keep the current green phase"
            decision.approved = True
        elif starved is not None:
            # Already green on the required axis - nothing to do.
            decision.reason = "starved axis already green; keeping phase"
            decision.modified = False
        # else: keep the initial decision (agent request)

        # 2) Pass the final request to the controller (timing authority).
        decision.controller_result = self.controller.request_switch(decision.final_axis)
        return decision
