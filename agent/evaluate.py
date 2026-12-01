"""Evaluate the trained RL controller against a fixed-time baseline.

Both policies run in the *same* SUMO scenario over the same seed set, so the
comparison is reproducible. Results are written to
``models/evaluation_results.json`` for the dashboard's comparison tab.

Usage:
    python -m agent.evaluate --episodes 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agent.dqn_agent import DQNAgent
from agent.environment import SumoTrafficEnvironment
from config import (
    EVAL_EPISODES,
    EVAL_SEED,
    EVALUATION_RESULTS_PATH,
    FIXED_GREEN_DURATION,
    MODEL_SAVE_PATH,
    SUMO_BINARY,
)
from dashboard.metrics import aggregate_episodes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate RL vs fixed-time baseline in SUMO")
    p.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    p.add_argument("--seed", type=int, default=EVAL_SEED)
    p.add_argument("--model", default=str(MODEL_SAVE_PATH))
    p.add_argument("--out", default=str(EVALUATION_RESULTS_PATH))
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def run_policy(env: SumoTrafficEnvironment, episodes, seed, select_action) -> dict:
    """Run several episodes under one action-selection callable."""
    summaries = []
    for ep in range(episodes):
        state = env.reset(seed=seed + ep)
        done = False
        while not done:
            action = select_action(state)
            state, _, done, _ = env.step(action)
        summaries.append(env.finish_episode())
    return aggregate_episodes(summaries)


def main() -> None:
    args = parse_args()

    # ---- Fixed-time baseline ------------------------------------------------
    print("Evaluating fixed-time baseline ...")
    env_fixed = SumoTrafficEnvironment(sumo_binary="sumo-gui" if args.gui else SUMO_BINARY)
    env_fixed.controller.auto_green_duration = FIXED_GREEN_DURATION
    fixed = run_policy(env_fixed, args.episodes, args.seed, lambda s: 0)
    env_fixed.close()

    # ---- RL controller ------------------------------------------------------
    print("Evaluating RL controller ...")
    agent = DQNAgent()
    agent.load(args.model)
    env_rl = SumoTrafficEnvironment(sumo_binary="sumo-gui" if args.gui else SUMO_BINARY)

    def rl_policy(state):
        action, _ = agent.predict(state)
        return action

    rl = run_policy(env_rl, args.episodes, args.seed, rl_policy)
    env_rl.close()

    # ---- Output -------------------------------------------------------------
    result = {
        "scenario": "junction.rou.xml: off-peak 300-540 veh/h + peak 540-1080 veh/h",
        "episodes": args.episodes,
        "seed": args.seed,
        "period_seconds": round(rl.get("seconds", 0.0), 1),
        "metrics": {
            "average_waiting_per_vehicle_s": {
                "fixed_time": round(fixed.get("average_waiting_per_vehicle_s", 0.0), 2),
                "rl": round(rl.get("average_waiting_per_vehicle_s", 0.0), 2),
            },
            "total_waiting_s": {
                "fixed_time": round(fixed.get("total_waiting_s", 0.0), 1),
                "rl": round(rl.get("total_waiting_s", 0.0), 1),
            },
            "average_queue_length": {
                "fixed_time": round(fixed.get("average_queue_length", 0.0), 2),
                "rl": round(rl.get("average_queue_length", 0.0), 2),
            },
            "max_queue_length": {
                "fixed_time": round(fixed.get("max_queue_length", 0.0), 2),
                "rl": round(rl.get("max_queue_length", 0.0), 2),
            },
            "throughput": {
                "fixed_time": round(fixed.get("throughput", 0.0), 2),
                "rl": round(rl.get("throughput", 0.0), 2),
            },
            "switch_count": {
                "fixed_time": round(fixed.get("switch_count", 0.0), 2),
                "rl": round(rl.get("switch_count", 0.0), 2),
            },
            "max_direction_wait_s": {
                "fixed_time": round(fixed.get("max_direction_wait_s", 0.0), 2),
                "rl": round(rl.get("max_direction_wait_s", 0.0), 2),
            },
            "safety_violations": {
                "fixed_time": fixed.get("safety_violations", 0),
                "rl": rl.get("safety_violations", 0),
            },
        },
        "rl_details": rl,
        "fixed_details": fixed,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nResults written to {out}")

    # Terminal table
    print("\n{:<36}{:>12}{:>12}".format("Metric", "Fixed-time", "RL"))
    print("-" * 60)
    for name, values in result["metrics"].items():
        if name == "safety_violations":
            print(f"{name:<36}{int(values['fixed_time']):>12}{int(values['rl']):>12}")
        else:
            print(f"{name:<36}{values['fixed_time']:>12.2f}{values['rl']:>12.2f}")


if __name__ == "__main__":
    main()