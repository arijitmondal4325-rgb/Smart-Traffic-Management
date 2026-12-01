"""Signal phase definitions and per-direction signal mapping.

A single traffic light controls the whole junction. Two directions always share
one green phase, which keeps conflicting movements from ever being green at the
same time:

    NS phase  : North + South green (East + West red)
    EW phase  : East + West green  (North + South red)

Between two greens there is a yellow transition. The four controller states are
abstract and mapped to concrete hardware/simulator phases elsewhere:

    SUMO tlLogic (junction.net.xml) mapping is defined in ``config.SUMO_PHASE_INDEX``.
"""

from __future__ import annotations

from typing import Dict

from config import AXIS_EW, AXIS_NS, DIRECTIONS

# Controller state names
NS_GREEN = "NS_GREEN"
NS_YELLOW = "NS_YELLOW"
EW_GREEN = "EW_GREEN"
EW_YELLOW = "EW_YELLOW"

PHASE_STATES = (NS_GREEN, NS_YELLOW, EW_GREEN, EW_YELLOW)

# Which axis a state belongs to (NS / EW).
PHASE_AXIS: Dict[str, int] = {
    NS_GREEN: AXIS_NS,
    NS_YELLOW: AXIS_NS,
    EW_GREEN: AXIS_EW,
    EW_YELLOW: AXIS_EW,
}

# Axis -> state currently green for that axis.
AXIS_GREEN_STATE: Dict[int, str] = {
    AXIS_NS: NS_GREEN,
    AXIS_EW: EW_GREEN,
}

# Axis -> yellow (transition) state for that axis.
AXIS_YELLOW_STATE: Dict[int, str] = {
    AXIS_NS: NS_YELLOW,
    AXIS_EW: EW_YELLOW,
}

# State -> the axis that goes green after this state completes.
# During a yellow phase the next green axis is the *other* axis.
PHASE_NEXT_GREEN_AXIS: Dict[str, int] = {
    NS_YELLOW: AXIS_EW,
    EW_YELLOW: AXIS_NS,
    NS_GREEN: AXIS_NS,   # green stays until a switch starts
    EW_GREEN: AXIS_EW,
}

# Per-direction colour ("GREEN", "YELLOW", "RED") shown for every state.

# Directions belonging to each axis.
DIRECTIONS_OF_AXIS: Dict[int, tuple] = {
    AXIS_NS: ("North", "South"),
    AXIS_EW: ("East", "West"),
}


def direction_signal(phase_state: str, direction: str) -> str:
    """Return the signal colour a direction sees for a given phase state."""
    green_axis = PHASE_AXIS[phase_state]
    if direction in DIRECTIONS_OF_AXIS[green_axis]:
        return "YELLOW" if phase_state.endswith("YELLOW") else "GREEN"
    return "RED"


def all_direction_signals(phase_state: str) -> Dict[str, str]:
    """Return {direction: colour} snapshots for the whole junction."""
    return {d: direction_signal(phase_state, d) for d in DIRECTIONS}


PHASES_OK = all(PHASE_AXIS[s] in (AXIS_NS, AXIS_EW) for s in PHASE_STATES)