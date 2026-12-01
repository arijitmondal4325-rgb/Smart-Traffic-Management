# Smart Adaptive Traffic Management System

A modular, end-to-end prototype for adaptive traffic signal control with three tightly coupled pieces:

1. **Vision** – YOLO detection + tracking on four direction camera feeds (replay of recorded videos).
2. **Learning** – a Deep Q-Network trained in the **SUMO** simulator to decide when a green phase should continue or switch.
3. **Safety layer** – rule-based guarantees (min/max green, starvation prevention) that can override the agent.

A real-time **Streamlit dashboard** visualizes everything, and a head-to-head **RL vs. fixed-time** evaluation is
produced in the simulator (honest numbers, not fabricated).

```
Four camera videos
     │
     ▼
 YOLO/ByteTrack ──► per-direction vehicle counts, queue, waiting time
     │                            │
     │                            │ 18-dim state vector
     │                            ▼
     │          ┌────────┐   ┌──────────┐   ┌─────────────┐
     └─────────►│Manager │──►│RL action │──►│Safety layer │
                └────────┘   └──────────┘   └─────────────┘
                       │            ▲                 │
                       ▼            └── reward ────────┘
               SignalController (sole phase authority)
                       │
                       ▼
             Traffic light phases (green/yellow)
```

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit dashboard (live traffic, signal panel, waiting monitor, charts, RL comparison, system status) |
| `config.py` | Every tunable constant (state vector layout, DQN hyperparameters, SUMO paths, video resolution, safety timing) |
| `traffic/` | `state.py` (18-dim state + explanations), `phases.py` (direction→signal model), `signal_controller.py` (phase machine), `manager.py` (orchestrator + background worker thread) |
| `vision/` | `video_input.py` (frame sources), `detector.py` (YOLO), `tracker.py` (ByteTrack + per-direction registries), `waiting_time.py` (stopped-frame estimator) |
| `agent/` | `replay_buffer.py`, `dqn_agent.py` (PyTorch DQN), `environment.py` (SUMO wrapper → same state vector as vision), `train.py`, `evaluate.py` |
| `safety/` | `safety_shield.py` (rule overrides for the vision pipeline) |
| `dashboard/` | `metrics.py` (history recorder), `charts.py` (Plotly figures) |
| `tests/` | pytest suite: 23 tests covering state vector, controller, shield, vision estimator, agent/dqn |
| `models/` | trained DQN (`dqn_traffic_model.pth`) + `evaluation_results.json` + `training_plot.png` |
| `data/` | `uploads/` (user videos), `videos/` (drop-in videos), `training_log.csv` |

> The old files at the project root (`main.py`, `yolo_video.py`, `sumo_dqn.py`, ...) are the previous experiment and
> are kept untouched. All new work lives in the folders above.

## Setup

```powershell
# 1. Create the working environment (only .venv is used)
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# 2. Add your four direction videos (north.mp4, south.mp4, east.mp4, west.mp4)
#    Put them in data/videos/ or in the project root, or upload them
#    from inside the dashboard. Missing feeds are handled as "offline".
```

The system is on Windows (PowerShell shown); `venv/` is a broken leftover environment — do not use it.

## Run the dashboard

```powershell
.\.venv\Scripts\streamlit run app.py
```

From the sidebar: pick a policy, optionally upload videos, then press **▶ Start**.
The dashboard auto-refreshes while the vision pipeline runs in a background thread.
Toggle **Pause / Resume / Stop** as needed.

### Policies

- **Auto** – uses the trained DQN when `models/dqn_traffic_model.pth` exists, otherwise fixed-time.
- **RL** – always uses the DQN (requires a trained model, else falls back).
- **Fixed-time** – a fixed green schedule (the baseline for comparison).

Every phase is constrained by `SignalController` (min green, max green, yellow interval); the agent and safety
layer only *request* switches — the controller is the sole phase authority.

## Train the DQN (in the SUMO simulator)

The simulator (not the videos) is used for training/evaluation so we have a controlled, repeatable environment.

Requirements: **sumo** and **traci** on PATH/Python. Verify with `sumo --version`.

```powershell
.\.venv\Scripts\python -m agent.train --episodes 100 --seed 42
```

- Writes the best model to `models/dqn_traffic_model.pth`, a training log to `data/training_log.csv`, and a
  reward plot to `models/training_plot.png`.
- State: same 18-dim vector as the vision pipeline (counts/queue/wait, scaled, + active green + phase elapsed).
- Reward at each decision: negative weighted sum of queue length, waiting time, and switch penalty; plus small
  throughput and per-direction-fair (starvation) bonuses.
- Episode = 100 decisions (1000 simulation seconds) over the fixed traffic scenario `junction.rou.xml`.

### Scenario

`junction.rou.xml` uses a single common route (validated by the SUMO sanity test). It combines an off-peak
period (0–500 s, 300–540 veh/h) with a peak period (500–1000 s, 540–1080 veh/h). There are no conflicting
movements, so the signal only serves one axis at a time (that matches the single-light setup of the videos).

## Evaluate RL vs fixed-time

```powershell
.\.venv\Scripts\python -m agent.evaluate --episodes 5 --seed 7
```

Writes real measured metrics to `models/evaluation_results.json` (shown in the dashboard's
**RL vs Fixed-time** tab). Example from a 3-episode run (10-minute scenario, off-peak+peak):

| Metric | Fixed-time | RL (4-episode model) |
| --- | ---: | ---: |
| Average waiting per vehicle | 441.6 s | **109.5 s** |
| Total waiting time | 247 293 s | **62 539 s** |
| Average queue length | 14.95 | **9.36** |
| Max queue length | 55 | **40** |
| Throughput | 560 | **571** |
| Switch count | 22 | **55** |
| Max direction wait | 48 s | **21 s** |
| Safety violations | 0 | **0** |

> Honest caveat: the numbers above were reproduced with a DQN trained for only a few episodes (sanity run).
> Train for more episodes to push the result further. The evaluation always runs *real* simulator episodes for
> both policies with identical seeds — nothing is hand-crafted.

## How the waiting time is measured

1. YOLO detects vehicles in each direction frame; ByteTrack assigns stable track IDs (no double counting).
2. A vehicle starts "waiting" only after staying nearly stationary (`MOVEMENT_THRESHOLD_PX`) for
   `WAITING_THRESHOLD_FRAMES` consecutive frames (else a stopped car in traffic is not a wait).
3. Waiting time accumulates `1/fps` seconds per subsequent stationary frame until it crosses the road.
4. Registry per direction reports count, waiting count, total/avg/max waiting time.
   `max waiting >= MAX_ALLOWED_DIRECTION_WAIT` triggers the safety starvation override.

All constants live in `config.py`; explainability metadata (which inputs went into a decision) is carried by
`TrafficState` and shown in the dashboard's **Signal Control** tab.

## Run the tests

```powershell
.\.venv\Scripts\python -m pytest tests -q
```

23 tests: state vector round-trip + min/max green rules, controller switching/yellow timing, safety shield
starvation/override, waiting estimator, DQN shape/save/load, replay buffer, and a smoke test of the SUMO
environment (skipped if `sumo` isn't on PATH).

## Non-goals / honest limitations

- **Prototype, not production traffic control.** No physical traffic lights are driven; the dashboard fully
  controls its own light phase for a simulator/video replay.
- **Waiting time is timestamp-estimated** from track distance moved per frame — it is not a telemetry-based
  measure (no GPS/beacon). Accuracy depends on detection stability.
- **RL is trained in simulation, deployed on video intuition.** The DQN interacts with SUMO; in the dashboard it
  is applied *ad hoc* to the real pipeline on the latest state. Domain mismatch is expected — the safety layer
  and controller caps guarantee bounded behavior regardless.
- **Three feeds by default.** `west.mp4` was not provided; the West direction is simply "offline".
- **Performance.** CPU-only YOLO limits real-time throughput (~4–6 decision ticks/s with three cameras).
  Raise `PROCESS_FPS` in `config.py` for a lighter loop or use a GPU.