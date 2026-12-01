"""Signal controller: a safe, timed state machine for the junction light.

The controller is the *only* place that decides the concrete phase of the
traffic light. The RL agent and the safety shield only *request* a switch to a
green axis (NS or EW); the controller decides **when** that switch may happen
by enforcing:

* minimum green duration (no switch away too early),
* yellow transition between greens,
* maximum green duration (safety auto-switch, so no direction is stuck forever),
* optional fixed-time auto-cycle used for the baseline comparison.

Requests are queued when a switch is asked before the minimum-green has been
served; the queued switch takes effect the moment the minimum is satisfied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from config import AXIS_EW, AXIS_NS
from traffic.phases import (
    AXIS_GREEN_STATE,
    AXIS_YELLOW_STATE,
    NS_GREEN,
    PHASE_AXIS,
)


@dataclass
class SwitchEvent:
    """Record of a completed signal switch."""

    time: float
    from_axis: int
    to_axis: int


@dataclass
class RequestResult:
    """Outcome of a switch request."""

    axis: Optional[int]          # requested axis (None = no request)
    started_now: bool            # yellow transition began immediately
    queued: bool                 # request kept until minimum green is met
    ignored: bool                # request not possible (e.g. already switching)
    reason: str


class SignalController:
    """State machine over the four phase states."""

    def __init__(
        self,
        min_green: float,
        max_green: float,
        yellow_duration: float,
        all_red_duration: float = 0.0,
        auto_green_duration: Optional[float] = None,
        start_axis: int = AXIS_NS,
    ) -> None:
        self.min_green = float(min_green)
        self.max_green = float(max_green)
        self.yellow_duration = float(yellow_duration)
        self.all_red_duration = float(all_red_duration)
        # Fixed-time behaviour: auto-switch every N seconds of green.
        self.auto_green_duration = auto_green_duration

        self.start_axis = start_axis
        self.reset()

    # ------------------------------------------------------------------
    def reset(self, start_axis: Optional[int] = None) -> None:
        self.start_axis = self.start_axis if start_axis is None else int(start_axis)
        self._state = AXIS_GREEN_STATE[self.start_axis]
        self._state_elapsed = 0.0          # seconds inside the current state
        self._switching = False            # True while in yellow/all-red
        self._pending_axis: Optional[int] = None
        self._last_switch_time = 0.0
        self._sim_time = 0.0
        self._switches: List[SwitchEvent] = []
        self._last_request: Optional[RequestResult] = None

    # ------------------------------------------------------------------
    # Read-only helpers
    # ------------------------------------------------------------------
    @property
    def state(self) -> str:
        return self._state

    @property
    def active_green(self) -> int:
        """Axis currently receiving green (kept during yellow)."""
        return PHASE_AXIS[self._state]

    @property
    def is_green(self) -> bool:
        return self._state.endswith("GREEN")

    @property
    def state_elapsed(self) -> float:
        return self._state_elapsed

    @property
    def is_switching(self) -> bool:
        return self._switching

    @property
    def pending_axis(self) -> Optional[int]:
        return self._pending_axis

    @property
    def next_green_axis(self) -> Optional[int]:
        """Axis that will be green next (during yellow or a queued switch)."""
        if self.is_green:
            return None
        return AXIS_NS if self.active_green == AXIS_EW else AXIS_EW

    @property
    def last_switch_time(self) -> float:
        return self._last_switch_time

    @property
    def switch_count(self) -> int:
        return sum(1 for _ in self._switches)

    @property
    def switch_history(self) -> List[SwitchEvent]:
        return list(self._switches)

    @property
    def sim_time(self) -> float:
        return self._sim_time

    @property
    def is_clear_to_switch(self) -> bool:
        """Minimum green has been served and we are not mid-transition."""
        return self.is_green and not self._switching and self._state_elapsed >= self.min_green

    # ------------------------------------------------------------------
    def request_switch(self, target_axis: Optional[int]) -> RequestResult:
        """Ask the controller to move green to ``target_axis``.

        Returns a :class:`RequestResult` describing what happened.
        """
        if target_axis is None:
            result = RequestResult(None, False, False, True, "no request")
        elif self._switching or not self.is_green:
            result = RequestResult(
                target_axis, False, False, True,
                f"already in {self._state}; request ignored",
            )
        elif target_axis == self.active_green:
            result = RequestResult(
                target_axis, False, False, False,
                "target axis already green",
            )
        elif self.is_clear_to_switch:
            self._start_switch(target_axis)
            result = RequestResult(
                target_axis, True, False, False,
                f"min-green served ({self._state_elapsed:.1f}s); switching now",
            )
        else:
            self._pending_axis = target_axis
            result = RequestResult(
                target_axis, False, True, False,
                f"queued; min-green remaining {self.min_green - self._state_elapsed:.1f}s",
            )
        self._last_request = result
        return result

    # ------------------------------------------------------------------
    def update(self, dt: float) -> None:
        """Advance the clock by ``dt`` seconds and resolve transitions."""
        dt = max(0.0, float(dt))
        self._sim_time += dt
        self._state_elapsed += dt

        if self._switching:
            # Inside yellow (and optional all-red): finish when duration elapsed.
            total_transition = self.yellow_duration + self.all_red_duration
            if self._state_elapsed >= total_transition:
                self._complete_switch()
            return

        if not self.is_green:
            # Defensive: a non-green, non-switching state should not happen.
            self._state_elapsed = 0.0
            self._state = AXIS_GREEN_STATE[self.active_green]
            return

        # --- green phase logic --------------------------------
        # 1) Safety: maximum green duration forces a switch.
        if self._state_elapsed >= self.max_green and self._pending_axis is None:
            other = AXIS_EW if self.active_green == AXIS_NS else AXIS_NS
            self._pending_axis = other

        # 2) Fixed-time baseline auto-cycle.
        if (
            self.auto_green_duration is not None
            and self._pending_axis is None
            and self._state_elapsed >= self.auto_green_duration
        ):
            other = AXIS_EW if self.active_green == AXIS_NS else AXIS_NS
            self._pending_axis = other

        # 3) Apply a queued switch once minimum green is served.
        if self._pending_axis is not None and self._state_elapsed >= self.min_green:
            self._start_switch(self._pending_axis)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _start_switch(self, target_axis: int) -> None:
        self._state = AXIS_YELLOW_STATE[self.active_green]
        self._state_elapsed = 0.0
        self._switching = True
        self._pending_axis = target_axis

    def _complete_switch(self) -> None:
        target = self._pending_axis if self._pending_axis is not None else self.active_green
        from_axis = self.active_green
        self._state = AXIS_GREEN_STATE[target]
        self._state_elapsed = 0.0
        self._switching = False
        self._pending_axis = None
        self._last_switch_time = self._sim_time
        self._switches.append(SwitchEvent(self._sim_time, from_axis, target))

    # ------------------------------------------------------------------
    def snapshot(self) -> Dict[str, object]:
        """Compact status used by the dashboard."""
        return {
            "phase_state": self._state,
            "active_green_axis": "NS" if self.active_green == AXIS_NS else "EW",
            "phase_elapsed_s": round(self._state_elapsed, 2),
            "switching": self._switching,
            "pending_axis": "NS" if self._pending_axis == AXIS_NS else (
                "EW" if self._pending_axis == AXIS_EW else None
            ),
            "next_green_axis": "NS" if self.next_green_axis == AXIS_NS else (
                "EW" if self.next_green_axis == AXIS_EW else None
            ),
            "switch_count": self.switch_count,
            "sim_time_s": round(self._sim_time, 2),
        }