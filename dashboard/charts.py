"""Plotly chart builders for the Streamlit dashboard.

All functions take data that was actually produced by the pipeline (manager
history, evaluation JSON) - nothing is fabricated here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import plotly.graph_objects as go

from config import DIRECTIONS

_DIRECTION_COLORS = {
    "North": "#1f77b4",
    "South": "#ff7f0e",
    "East": "#2ca02c",
    "West": "#d62728",
}


def _history_series(history: List[Dict[str, object]]) -> Dict[str, List[float]]:
    """Split a history of tick snapshots into per-direction arrays."""
    out = {key: [] for key in ("vehicle_count", "waiting_count", "total_waiting")}
    out["time"] = []
    out["active_green"] = []
    for tick in history:
        out["time"].append(float(tick["time"]))
        out["active_green"].append(1.0 if tick["active_green"] == "NS" else 0.0)
        for key in ("vehicle_count", "waiting_count", "total_waiting"):
            out[key].append({d: float(tick[key][d]) for d in DIRECTIONS})
    return out


# ==================================================================
# Live cards / bars
# ==================================================================
def vehicle_count_bars(latest: Dict[str, int]) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=DIRECTIONS,
        y=[latest.get(d, 0) for d in DIRECTIONS],
        marker_color=[_DIRECTION_COLORS[d] for d in DIRECTIONS],
    ))
    fig.update_layout(title="Vehicles detected by direction", yaxis_title="Vehicles")
    return fig


def waiting_vehicles_bars(latest: Dict[str, int]) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=DIRECTIONS,
        y=[latest.get(d, 0) for d in DIRECTIONS],
        marker_color=[_DIRECTION_COLORS[d] for d in DIRECTIONS],
    ))
    fig.update_layout(title="Waiting vehicles by direction", yaxis_title="Vehicles")
    return fig


def waiting_time_bars(latest: Dict[str, float]) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=DIRECTIONS,
        y=[latest.get(d, 0.0) for d in DIRECTIONS],
        marker_color=[_DIRECTION_COLORS[d] for d in DIRECTIONS],
    ))
    fig.update_layout(title="Total waiting time by direction", yaxis_title="Seconds")
    return fig


# ==================================================================
# Trends
# ==================================================================
def queue_trend(history: List[Dict[str, object]]) -> go.Figure:
    series = _history_series(history)
    fig = go.Figure()
    for d in DIRECTIONS:
        fig.add_trace(go.Scatter(
            x=series["time"],
            y=[v[d] for v in series["waiting_count"]],
            mode="lines",
            name=d,
            line=dict(color=_DIRECTION_COLORS[d]),
        ))
    fig.update_layout(title="Queue length over time", xaxis_title="Replay time (s)",
                      yaxis_title="Waiting vehicles")
    return fig


def waiting_trend(history: List[Dict[str, object]]) -> go.Figure:
    series = _history_series(history)
    fig = go.Figure()
    for d in DIRECTIONS:
        fig.add_trace(go.Scatter(
            x=series["time"],
            y=[v[d] for v in series["total_waiting"]],
            mode="lines",
            name=d,
            line=dict(color=_DIRECTION_COLORS[d]),
        ))
    fig.update_layout(title="Total waiting time over time", xaxis_title="Replay time (s)",
                      yaxis_title="Seconds")
    return fig


def signal_phase_history(history: List[Dict[str, object]]) -> go.Figure:
    series = _history_series(history)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=series["time"],
        y=series["active_green"],
        mode="lines",
        name="Green axis (1=NS)",
        line=dict(color="#555555", shape="hv"),
    ))
    fig.update_layout(
        title="Signal phase history (green axis)",
        xaxis_title="Replay time (s)",
        yaxis_title="Axis",
        yaxis=dict(tickvals=[0, 1], ticktext=["EW", "NS"]),
    )
    return fig


def comparison_chart(results_path: Optional[Path]) -> Optional[go.Figure]:
    """Grouped bar chart of fixed-time vs RL metrics from evaluation_results.json."""
    if results_path is None or not Path(results_path).exists():
        return None
    with open(results_path, encoding="utf-8") as fh:
        data = json.load(fh)

    labels = {
        "average_waiting_per_vehicle_s": "Avg waiting/vehicle (s)",
        "total_waiting_s": "Total waiting (s)",
        "average_queue_length": "Avg queue length",
        "max_queue_length": "Max queue length",
        "throughput": "Throughput (veh)",
        "switch_count": "Signal switches",
        "max_direction_wait_s": "Max dir. wait (s)",
    }
    metrics = data.get("metrics", {})
    fig = go.Figure()
    parts = []
    for key, label in labels.items():
        if key not in metrics:
            continue
        parts.append((label, float(metrics[key]["fixed_time"]), float(metrics[key]["rl"])))

    if not parts:
        return None

    fig.add_trace(go.Bar(
        x=[p[0] for p in parts],
        y=[p[1] for p in parts],
        name="Fixed-time",
        marker_color="#8ca0b3",
    ))
    fig.add_trace(go.Bar(
        x=[p[0] for p in parts],
        y=[p[2] for p in parts],
        name="RL (DQN)",
        marker_color="#2ca02c",
    ))
    fig.update_layout(
        title=f"RL vs fixed-time comparison ({data.get('episodes', '?')} episodes) - lower is better except throughput",
        barmode="group",
        xaxis_title="Metric",
        yaxis_title="Value",
    )
    return fig