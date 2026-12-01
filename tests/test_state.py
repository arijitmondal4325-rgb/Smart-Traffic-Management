"""Unit tests for the traffic state and signal controller."""

import numpy as np
import pytest

from config import DIRECTIONS, STATE_SIZE
from traffic.phases import (
    NS_GREEN,
    direction_signal,
)
from traffic.signal_controller import SignalController
from traffic.state import TrafficState


def test_state_vector_layout_and_scaling():
    raw = {
        d: {
            "vehicle_count": 5.0,
            "waiting_vehicle_count": 3.0,
            "total_waiting_time": 120.0,
            "max_waiting_time": 60.0,
        }
        for d in DIRECTIONS
    }
    state = TrafficState.build(raw, active_green=1, phase_state="EW_GREEN", phase_elapsed=30.0)
    vec = state.to_vector(scaled=True)
    assert vec.shape == (STATE_SIZE,)
    assert vec.dtype == np.float32

    # First group is North: count 5, queue 3, waiting 2.0 (120/60), max 1.0 (60/60)
    n0 = vec[0:4]
    assert n0[0] == 5.0 and n0[1] == 3.0 and n0[2] == pytest.approx(2.0) and n0[3] == pytest.approx(1.0)

    # Tail: active green (EW = 1) and phase_elapsed_norm = 30 / 60 = 0.5
    assert vec[-2] == 1.0
    assert vec[-1] == pytest.approx(0.5)


def test_state_roundtrip_from_vector():
    raw = {
        d: {
            "vehicle_count": float(i + 1),
            "waiting_vehicle_count": float(i),
            "total_waiting_time": float((i + 1) * 30.0),
            "max_waiting_time": float(i * 5.0),
        }
        for i, d in enumerate(DIRECTIONS)
    }
    state = TrafficState.build(raw, active_green=0, phase_state=NS_GREEN, phase_elapsed=15.0)
    vec = state.to_vector(scaled=True)
    rebuilt = TrafficState.from_vector(vec)
    for d in DIRECTIONS:
        assert rebuilt.directions[d].total_waiting_time == pytest.approx(
            state.directions[d].total_waiting_time, rel=1e-3
        )


def test_minimum_green_is_enforced():
    ctrl = SignalController(min_green=15.0, max_green=60.0, yellow_duration=3.0)
    # Ask to switch immediately: green has not served its minimum.
    result = ctrl.request_switch(1)
    assert result.queued is True
    assert ctrl.state == NS_GREEN

    # Advance less than min green: still NS green.
    ctrl.update(5.0)
    assert ctrl.state == NS_GREEN

    # Advance till min green is served: queued switch starts yellow.
    ctrl.update(11.0)
    assert ctrl.state == "NS_YELLOW"

    # Yellow finishes -> EW green, one complete switch recorded.
    ctrl.update(3.0)
    assert ctrl.state == "EW_GREEN"
    assert ctrl.switch_count == 1


def test_maximum_green_forces_switch():
    ctrl = SignalController(min_green=15.0, max_green=30.0, yellow_duration=3.0)
    ctrl.update(31.0)
    assert ctrl.state == "NS_YELLOW"
    ctrl.update(3.0)
    assert ctrl.state == "EW_GREEN"


def test_fixed_time_auto_cycle():
    ctrl = SignalController(min_green=10.0, max_green=60.0, yellow_duration=3.0, auto_green_duration=20.0)
    ctrl.update(21.0)   # auto switch scheduled after auto duration
    assert ctrl.state == "NS_YELLOW"
    ctrl.update(3.0)
    assert ctrl.state == "EW_GREEN"
    ctrl.update(20.0)   # auto switch again
    assert ctrl.state == "EW_YELLOW"


def test_no_conflicting_direction_signals():
    ctrl = SignalController(min_green=15.0, max_green=60.0, yellow_duration=3.0)
    ctrl.update(20.0)
    assert ctrl.state == NS_GREEN
    n, s = direction_signal(ctrl.state, "North"), direction_signal(ctrl.state, "South")
    e, w = direction_signal(ctrl.state, "East"), direction_signal(ctrl.state, "West")
    assert n == "GREEN" and s == "GREEN" and e == "RED" and w == "RED"