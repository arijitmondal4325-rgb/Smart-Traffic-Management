"""Unit tests for the safety shield."""

from safety.safety_shield import SafetyShield
from traffic.signal_controller import SignalController


def _build(max_direction_wait=90.0):
    ctrl = SignalController(min_green=15.0, max_green=60.0, yellow_duration=3.0)
    shield = SafetyShield(ctrl, max_direction_wait=max_direction_wait)
    return ctrl, shield


def test_shield_approves_agent_request():
    ctrl, shield = _build()
    ctrl.update(20.0)  # NS green served min duration
    decision = shield.decide(3, waiting_by_direction={d: 5.0 for d in ("North", "South", "East", "West")})
    assert decision.target_axis == 1        # action 3 -> EW
    assert decision.final_axis == 1
    assert decision.modified is False
    assert ctrl.state == "NS_YELLOW"        # controller accepted the switch


def test_starvation_overrides_agent():
    ctrl, shield = _build(max_direction_wait=90.0)
    ctrl.update(20.0)
    # Agent chose to keep NS green (action 0) but East is starved.
    decision = shield.decide(
        0,
        waiting_by_direction={"North": 20.0, "South": 20.0, "East": 120.0, "West": 20.0},
    )
    assert decision.final_axis == 1         # forced to EW
    assert decision.modified is True
    assert decision.reason.startswith("starvation-prevention")


def test_starvation_keeps_target_when_agent_agrees():
    ctrl, shield = _build(max_direction_wait=90.0)
    ctrl.update(20.0)
    # East starved and the agent already asks for EW green: no modification.
    decision = shield.decide(3, waiting_by_direction={"East": 120.0, "West": 20.0, "North": 0.0, "South": 0.0})
    assert decision.final_axis == 1
    assert decision.modified is False
    assert ctrl.state == "NS_YELLOW"        # request accepted by controller


def test_keep_action():
    ctrl, shield = _build()
    decision = shield.decide(0)
    assert decision.raw_action == 0
    assert decision.controller_result is not None
    assert ctrl.state == "NS_GREEN"


def test_controller_is_sole_phase_authority():
    ctrl, shield = _build()
    # Even a giant wait cannot bypass min-green: request gets queued.
    decision = shield.decide(
        3,
        waiting_by_direction={"East": 500.0, "West": 500.0, "North": 0.0, "South": 0.0},
    )
    ctrl.update(5.0)
    assert ctrl.state == "NS_GREEN"          # min green not served yet
    ctrl.update(11.0)
    assert ctrl.state == "NS_YELLOW"         # switch only happens now
    ctrl.update(3.0)
    assert ctrl.state == "EW_GREEN"