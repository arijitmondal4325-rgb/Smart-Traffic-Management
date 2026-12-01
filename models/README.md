# models/

Trained artifacts produced by this project:

- `dqn_traffic_model.pth` - PyTorch weights of the DQN controller
  (architecture is defined in `agent/dqn_agent.py`, created by `agent/train.py`).
- `evaluation_results.json` - fixed-time vs RL comparison produced by
  `agent/evaluate.py` (read by the dashboard "Comparison" tab).
- `yolo11n.pt` - optional copy of the YOLO weights (default is the one in the
  project root, downloaded automatically by Ultralytics on first use).

None of these files exist until you run the training / evaluation scripts. The
dashboard runs in fallback fix-timed mode when no DQN weights are present and
labels this clearly.