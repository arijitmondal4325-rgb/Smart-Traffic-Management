"""Streamlit dashboard for the Smart Adaptive Traffic Management System.

Run with:
    streamlit run app.py

The heavy vision work happens in a background thread (see TrafficManager), so
the UI stays responsive. Every number shown here comes from the actual pipeline
(snapshot of the manager) - nothing is fabricated.
"""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

import config as CFG
from dashboard import charts
from traffic.manager import TrafficManager

st.set_page_config(
    page_title="Smart Adaptive Traffic Management",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Singleton manager (survives Streamlit reruns)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_manager() -> TrafficManager:
    manager = TrafficManager(policy_mode="auto")
    if CFG.MODEL_SAVE_PATH.exists():
        manager.load_agent(CFG.MODEL_SAVE_PATH)
    return manager


MANAGER = get_manager()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _save_upload(upload, direction: str) -> Path:
    CFG.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    path = CFG.UPLOADS_DIR / f"{direction.lower()}.mp4"
    path.write_bytes(upload.getbuffer())
    return path


def _image(frame, caption: str, offline: bool):
    if offline or frame is None:
        st.info(f"{caption} - no feed")
        return
    st.image(frame[:, :, ::-1], caption=caption, width="stretch")


def _signal_badge(color: str) -> str:
    return {"GREEN": "🟢 GREEN", "YELLOW": "🟡 YELLOW", "RED": "🔴 RED"}.get(color, color)


# ---------------------------------------------------------------------------
# Sidebar - configuration and controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🚦 Smart Adaptive Traffic")
    st.caption("RL-based traffic signal control | per-direction video input")

    st.subheader("Mode")
    mode = st.radio(
        "Controller policy",
        ["auto", "rl", "fixed"],
        index=0,
        format_func=lambda m: {
            "auto": "Auto (RL if model available)",
            "rl": "RL (requires trained model)",
            "fixed": "Fixed-time baseline",
        }[m],
        help="'auto' uses the trained DQN when models/dqn_traffic_model.pth exists, "
             "otherwise falls back to a fixed-time schedule.",
    )

    model_exists = CFG.MODEL_SAVE_PATH.exists()
    if model_exists:
        st.success(f"DQN model detected: {CFG.MODEL_SAVE_PATH.name}")
    else:
        st.warning("No trained model yet. Train one with: python -m agent.train")

    st.subheader("Direction videos")
    st.caption("Upload a video for each direction you want to process. "
               "Missing directions show as offline. No fallback to default videos.")

    uploads = {}
    cols = st.columns(2)
    for i, d in enumerate(CFG.DIRECTIONS):
        uploads[d] = cols[i % 2].file_uploader(
            f"{d} camera", type=["mp4", "avi", "mov"], key=f"up_{d}"
        )

    if st.button("Apply uploaded videos", width="stretch"):
        applied = [d for d in CFG.DIRECTIONS if uploads[d] is not None]
        if applied:
            for d in applied:
                _save_upload(uploads[d], d)
            # Re-read video paths from config (now includes uploads) and pass to manager
            new_video_paths = CFG.resolve_video_paths()
            MANAGER.reconfigure(new_video_paths)
            st.toast(f"Applied: {', '.join(applied)}")
        else:
            st.warning("No videos selected to apply.")

    if MANAGER.agent_loaded and model_exists:
        st.session_state["policy_mode"] = mode
        MANAGER.set_policy_mode(mode)
    elif mode == "rl":
        st.error("RL selected but models/dqn_traffic_model.pth is missing. Falling back.")
        MANAGER.set_policy_mode("fixed")
    else:
        st.session_state["policy_mode"] = mode
        MANAGER.set_policy_mode(mode)

    st.divider()
    st.subheader("Controls")

    running = MANAGER.get_dashboard_snapshot()["running"]
    paused = MANAGER.get_dashboard_snapshot()["paused"]

    c1, c2 = st.columns(2)
    if c1.button("▶ Start", width="stretch", disabled=running):
        MANAGER.start()
    if c2.button("■ Stop", width="stretch", disabled=not running):
        MANAGER.stop()

    c3, c4 = st.columns(2)
    if c3.button("⏸ Pause", width="stretch", disabled=not (running and not paused)):
        MANAGER.pause()
    if c4.button("▶ Resume", width="stretch", disabled=not (running and paused)):
        MANAGER.resume()

    # Emergency manual override for traffic police
    st.divider()
    st.subheader("Emergency Override")
    st.caption("Traffic police can manually force green signal when YOLO detection fails")

    # Get current signal state - use controller's integer active_green (0=NS, 1=EW)
    snap = MANAGER.get_dashboard_snapshot()
    current_green_idx = MANAGER.controller.active_green  # integer 0 or 1
    current_phase = snap["controller"]["phase_state"]

    # Axis selection - index must be integer position (0 or 1) for st.radio
    override_axis_name = st.radio(
        "Force green axis",
        ["North-South (NS)", "East-West (EW)"],
        index=current_green_idx,
        help="Select which axis to force green for emergency vehicles"
    )
    # Convert selected label to axis index
    override_axis_index = 0 if override_axis_name == "North-South (NS)" else 1

    # Override button - only enable when running
    col_override = st.columns([1, 1, 1])
    # Disable if already on the selected axis
    already_on_selected = (current_green_idx == override_axis_index)
    override_enabled = running and not already_on_selected

    if col_override[1].button("🚨 Emergency Override", width="stretch",
                               disabled=not override_enabled):
        # Manually set policy to fixed and force the axis
        MANAGER.set_policy_mode("fixed")
        MANAGER.controller.auto_green_duration = CFG.FIXED_GREEN_DURATION
        # Force the controller to request switch
        MANAGER.controller.request_switch(override_axis_index)
        st.success(f"Emergency override: {override_axis_name} forced green")
        st.rerun()

    st.divider()
    st.subheader("Comparison")
    
    # Compare policies button
    if st.button("📊 Compare Fixed-time vs RL", width="stretch"):
        with st.spinner("Running comparison... This may take a moment."):
            result = run_comparison_session()
            if result is None:
                st.error("Comparison could not be completed. Make sure videos are loaded and a model exists.")
            else:
                fixed_stats, rl_stats, figure = result
                st.success("Comparison complete!")
                st.plotly_chart(figure, width="stretch")
                
                # Show stats comparison
                col1, col2 = st.columns(2)
                with col1:
                    st.caption("Fixed-time policy")
                    st.metric("Avg Waiting (s)", f"{fixed_stats.get('avg_waiting_s', 0):.1f}")
                    st.metric("Avg Queue Length", f"{fixed_stats.get('avg_queue_length', 0):.1f}")
                    st.metric("Total Waiting (s)", f"{fixed_stats.get('total_waiting_s', 0):.1f}")
                
                with col2:
                    st.caption("RL (DQN) policy")
                    st.metric("Avg Waiting (s)", f"{rl_stats.get('avg_waiting_s', 0):.1f}")
                    st.metric("Avg Queue Length", f"{rl_stats.get('avg_queue_length', 0):.1f}")
                    st.metric("Total Waiting (s)", f"{rl_stats.get('total_waiting_s', 0):.1f}")
                
                # Show improvement
                if fixed_stats.get('avg_waiting_s', 0) > 0:
                    improvement = (fixed_stats['avg_waiting_s'] - rl_stats['avg_waiting_s']) / fixed_stats['avg_waiting_s'] * 100
                    st.info(f"🟢 RL reduced average waiting time by {improvement:.1f}% compared to fixed-time")
    
    st.divider()
    auto_refresh = st.toggle("Auto-refresh view", value=True)

# ---------------------------------------------------------------------------
# Live snapshot
# ---------------------------------------------------------------------------
snap = MANAGER.get_dashboard_snapshot()
history = MANAGER.get_history()

st.title("Smart Adaptive Traffic Management System")
st.caption(
    "Recorded-video replay with YOLO detection + DQN-based adaptive signal control. "
    "Values update from the live processing pipeline. "
    "Missing directions show as offline."
)

per_dir = snap["per_direction"]

status_cols = st.columns(5)
status_cols[0].metric("Status", "RUNNING" if snap["running"] else ("PAUSED" if snap["paused"] else "STOPPED"))
status_cols[1].metric("Policy", snap["policy"])
status_cols[2].metric("Replay time", f"{snap['sim_time']:.1f}s")
status_cols[3].metric("Green axis", snap["env_state"]["active_green"])
status_cols[4].metric("Phase elapsed", f"{snap['env_state']['phase_elapsed']:.1f}s")

if snap["all_finished"] and not snap["running"] and snap["ticks"] > 0:
    st.success("All camera feeds finished. Replay complete.")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_signal, tab_waiting, tab_charts, tab_compare, tab_status = st.tabs(
    ["Live Traffic Overview", "Signal Control", "Waiting-Time Monitor", "Visualizations", "RL vs Fixed-time", "System Status"]
)

# ------------------------- 1. Overview --------------------------------------
with tab_overview:
    st.subheader("Live overview")

    # Show only directions with uploaded videos (not offline)
    active_dirs = [d for d in CFG.DIRECTIONS if not per_dir[d]["offline"]]
    
    if not active_dirs:
        st.info("No videos uploaded. Use sidebar to add videos.")
    else:
        col_frames = st.columns(len(active_dirs))
        for i, d in enumerate(active_dirs):
            with col_frames[i]:
                pd_ = per_dir[d]
                frame = snap["frames"].get(d)
                if frame is not None:
                    if pd_.get("paused", False):
                        st.image(frame[:, :, ::-1], caption=f"{d} camera - PAUSED (RED)", width="stretch")
                    else:
                        st.image(frame[:, :, ::-1], caption=f"{d} camera - PLAYING (GREEN)", width="stretch")
                else:
                    st.info(f"{d} camera - waiting for frame...")

    st.markdown("---")
    data_rows = []
    active_dirs = [d for d in CFG.DIRECTIONS if not per_dir[d]["offline"]]
    for d in active_dirs:
        pd_ = per_dir[d]
        status = "PAUSED (RED)" if pd_.get("paused", False) else "PLAYING (GREEN)"
        data_rows.append({
            "Direction": d,
            "Status": status,
            "Vehicle Count": str(pd_["vehicle_count"]),
            "PCU": f"{pd_.get('pcu_count', 0):.1f}",
            "Waiting Vehicles": str(pd_["waiting_vehicle_count"]),
            "Waiting PCU": f"{pd_.get('waiting_pcu_count', 0):.1f}",
            "Total Waiting Time (s)": f"{pd_['total_waiting_time']:.1f}",
            "Max Wait (s)": f"{pd_['max_waiting_time']:.1f}",
            "Signal": _signal_badge(pd_["signal"]),
        })
    st.table(data_rows)

    st.markdown(
        "All counts come from YOLO tracking (unique track IDs, no double counting). "
        "PCU = Passenger Car Unit (car=1.0, motorcycle=0.5, bus=2.5, truck=3.0). "
        "Waiting time accumulates only while vehicles are detected. "
        "Video pauses on RED signal, resumes on GREEN. "
        "Directions without uploaded videos are not shown."
    )

# ------------------------- 2. Signal control --------------------------------
with tab_signal:
    st.subheader("Signal control panel")
    ctrl = snap["controller"]
    decision = snap["last_decision"]

    c = st.columns(4)
    c[0].metric("Current phase", ctrl["phase_state"])
    c[1].metric("Active green", ctrl["active_green_axis"])
    c[2].metric("Elapsed in phase", f"{ctrl['phase_elapsed_s']}s")
    c[3].metric("Pending switch", ctrl["pending_axis"] or "None")

    st.markdown("**Per-direction signal & video state**")
    active_dirs = [d for d in CFG.DIRECTIONS if not per_dir[d]["offline"]]
    cols = st.columns(len(active_dirs) if active_dirs else 1)
    for i, d in enumerate(active_dirs):
        with cols[i]:
            st.markdown(f"### {d}")
            if per_dir[d].get("paused", False):
                st.write(f"{_signal_badge(per_dir[d]['signal'])}  ⏸ PAUSED")
            else:
                st.write(f"{_signal_badge(per_dir[d]['signal'])}  ▶ PLAYING")

    st.markdown("---")
    st.subheader("Why did the controller act the way it did?")
    if decision is None:
        st.info("No decision made yet - start the replay.")
    else:
        st.write(f"**RL action:** {decision['action_name']} (raw index {decision['raw_action']})")
        if decision["q_values"] is not None:
            st.write(
                "Q-values:  "
                + "  |  ".join(
                    f"a{i}={qv:.4f}" for i, qv in enumerate(decision["q_values"])
                )
            )
        st.write(f"**Requested axis:** {decision['target_axis']}  →  **Final axis:** {decision['final_axis']}")
        st.write(f"**Safety modified:** {'YES' if decision['modified'] else 'No'}")
        st.write(f"**Decision reason:** {decision['reason']}")
        st.write(f"**Controller response:** {decision['controller']}")
        st.write(f"**Switched this tick:** {'Yes' if decision['switched'] else 'No'}")
        # Only show waiting for active directions
        waiting_active = {d: v for d, v in decision["waiting_by_dir"].items() if not per_dir[d]["offline"]}
        st.write(
            "Measured inputs used for this decision: "
            + ", ".join(f"{d}={v}s" for d, v in waiting_active.items())
        )

        st.caption(
            "The explanation is built from measurable inputs (state vector, Q-values, "
            "waiting times) and rule-based safety interventions - it is not a guessed "
            "narrative."
        )

# ------------------------- 3. Waiting-time monitor --------------------------
with tab_waiting:
    st.subheader("Waiting-time monitoring")

    active_dirs = [d for d in CFG.DIRECTIONS if not per_dir[d]["offline"]]
    max_wait_per_dir = {d: per_dir[d]["max_waiting_time"] for d in active_dirs}
    longest = max(max_wait_per_dir, key=max_wait_per_dir.get) if max_wait_per_dir else None

    cols = st.columns(4)
    total_wait = sum(per_dir[d]['total_waiting_time'] for d in active_dirs)
    cols[0].metric("Total waiting (active dirs)", f"{total_wait:.1f}s")
    cols[1].metric("Longest-waiting", longest or "—")
    cols[2].metric("Max observed wait", f"{max(max_wait_per_dir.values(), default=0.0):.1f}s")
    cols[3].metric("Highlight threshold", f"{CFG.MAX_ALLOWED_DIRECTION_WAIT:.0f}s")

    wait_rows = []
    for d in active_dirs:
        pd_ = per_dir[d]
        over = pd_["max_waiting_time"] >= CFG.MAX_ALLOWED_DIRECTION_WAIT
        video_status = "⏸ PAUSED (RED)" if pd_.get("paused", False) else "▶ PLAYING (GREEN)"
        wait_rows.append({
            "Direction": d,
            "Video": video_status,
            "Waiting vehicles": str(pd_["waiting_vehicle_count"]),
            "Waiting PCU": f"{pd_.get('waiting_pcu_count', 0):.1f}",
            "Total wait (s)": f"{pd_['total_waiting_time']:.1f}",
            "Avg wait (s)": f"{pd_['average_waiting_time']:.1f}",
            "Max wait (s)": f"{pd_['max_waiting_time']:.1f}",
            "Status": ("⚠ LONG WAITING" if over else "✓ OK"),
        })
    st.table(wait_rows)

    if any(r["Status"] == "⚠ LONG WAITING" for r in wait_rows):
        st.error(
            "A direction has been waiting past the configured limit - the safety layer "
            "will force its green phase."
        )

    st.markdown(
        "Waiting time is estimated per tracked vehicle: 1/fps seconds for every frame a "
        "vehicle stays nearly stationary, after passing the stopped-frame threshold. "
        "See config.py (WAITING_THRESHOLD_FRAMES, MOVEMENT_THRESHOLD_PX)."
    )

# ------------------------- 4. Visualizations --------------------------------
with tab_charts:
    st.subheader("Live charts (from pipeline data)")
    if len(history) < 2:
        st.info("Not enough data yet - start the replay to collect trends.")

    active_dirs = [d for d in CFG.DIRECTIONS if not per_dir[d]["offline"]]
    if active_dirs:
        st.plotly_chart(charts.waiting_vehicles_bars(
            {d: per_dir[d]["waiting_vehicle_count"] for d in active_dirs}
        ), width="stretch")
        st.plotly_chart(charts.waiting_time_bars(
            {d: per_dir[d]["total_waiting_time"] for d in active_dirs}
        ), width="stretch")

    if len(history) >= 2:
        st.plotly_chart(charts.queue_trend(history), width="stretch")
        st.plotly_chart(charts.signal_phase_history(history), width="stretch")

# ------------------------- 5. RL vs fixed-time ------------------------------
with tab_compare:
    st.subheader("RL vs fixed-time comparison (simulator)")
    fig = charts.comparison_chart(CFG.EVALUATION_RESULTS_PATH)
    if fig is None:
        st.info(
            "No evaluation results yet. Run:\n\n"
            "    python -m agent.train --episodes 30\n"
            "    python -m agent.evaluate --episodes 5\n\n"
            "This writes models/evaluation_results.json which appears here."
        )
    else:
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Measured in the SUMO simulator on the same junction scenario "
            "(junction.rou.xml), same seeds for both policies."
        )

# ------------------------- 6. System status --------------------------------
with tab_status:
    st.subheader("System status")

    status_rows = []
    active_dirs = [d for d in CFG.DIRECTIONS if not per_dir[d]["offline"]]
    for d in active_dirs:
        cam = snap["cameras"][d]
        pd_ = per_dir[d]
        video_state = "⏸ PAUSED (RED)" if pd_.get("paused", False) else "▶ PLAYING (GREEN)"
        status_rows.append({
            "Direction": d,
            "Feed": "connected",
            "Video State": video_state,
            "FPS": f"{cam['fps']:.1f}",
            "Frames": f"{cam['frames_read']}/{cam['frame_count']}",
            "Duration (s)": f"{cam['duration_s']:.1f}",
            "Error": cam["error"] or "—",
        })
    st.table(status_rows)

    core = st.columns(3)
    core[0].metric("Video processing", "active" if snap["running"] else "idle")
    core[1].metric("Detection/tracking", "YOLO v11 + ByteTrack")
    core[2].metric("RL model", "loaded" if snap["agent_loaded"] else ("error" if snap["agent_error"] else "not loaded"))

    st.write("**Runtime messages / errors:**")
    if snap["agent_error"]:
        st.error(snap["agent_error"])
    else:
        st.success("No runtime errors.")

    st.caption(
        "Mode: recorded-video replay. This is a software prototype - no physical "
        "traffic lights are controlled. Live-camera operation requires a stream source "
        "in vision/video_input.py."
    )

# ---------------------------------------------------------------------------
# Gentle auto-refresh so the dashboard keeps updating while the worker runs
# ---------------------------------------------------------------------------
if auto_refresh and snap["running"]:
    time.sleep(0.7)
    st.rerun()