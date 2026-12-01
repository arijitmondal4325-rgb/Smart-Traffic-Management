"""Train the DQN controller in the SUMO environment.

Usage:
    python -m agent.train --episodes 30
    python -m agent.train --episodes 30 --gui        # watch SUMO GUI
    python -m agent.train --load models/dqn_traffic_model.pth  # continue training

Writes:
    models/dqn_traffic_model.pth     best policy weights
    data/training_log.csv            reward per episode
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from agent.dqn_agent import DQNAgent
from agent.environment import SumoTrafficEnvironment
from config import (
    DATA_DIR,
    MAX_STEPS_PER_EPISODE,
    MODEL_SAVE_PATH,
    SUMO_BINARY,
    TRAIN_EPISODES,
    TRAINING_LOG_PATH,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DQN traffic controller in SUMO")
    p.add_argument("--episodes", type=int, default=TRAIN_EPISODES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gui", action="store_true", help="open SUMO GUI")
    p.add_argument("--save", default=str(MODEL_SAVE_PATH), help="output model path")
    p.add_argument("--load", default=None, help="optional existing model to continue")
    p.add_argument("--log", default=str(TRAINING_LOG_PATH), help="training log CSV")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    env = SumoTrafficEnvironment(
        sumo_binary="sumo-gui" if args.gui else SUMO_BINARY,
    )
    agent = DQNAgent()
    if args.load:
        agent.load(args.load)
        print(f"Loaded existing model from {args.load}")

    print(f"Training {args.episodes} episodes | state={agent.state_size} action={agent.action_size}")
    print(f"Device: {agent.device}\n")

    results_path = Path(args.log)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    episode_rows = []
    best_reward = float("-inf")
    best_path = Path(args.save)
    best_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        for episode in range(1, args.episodes + 1):
            state = env.reset(seed=(args.seed + episode))
            total_reward = 0.0
            steps = 0
            done = False

            while not done:
                action = agent.act(state, explore=True)
                next_state, reward, done, info = env.step(action)
                agent.remember(state, action, reward, next_state, done)
                loss = agent.replay(train=True)
                state = next_state
                total_reward += reward
                steps += info.get("interval_waiting", 0) * 0 + 1
                if steps * env.decision_interval >= MAX_STEPS_PER_EPISODE:
                    done = True

            episode_rows.append({
                "episode": episode,
                "total_reward": round(total_reward, 3),
                "steps": steps,
                "epsilon": round(agent.epsilon, 4),
                "loss": round(agent.last_loss or 0.0, 6),
                "switches": env.controller.switch_count,
            })

            if total_reward > best_reward:
                best_reward = total_reward
                agent.save(best_path)
                saved_best = True
            else:
                saved_best = False

            print(
                f"Episode {episode:03d}/{args.episodes} | "
                f"reward={total_reward:8.2f} | eps={agent.epsilon:.3f} | "
                f"loss={agent.last_loss if agent.last_loss is not None else 0:.4f} | "
                f"switches={env.controller.switch_count} | "
                f"{'SAVED (best)' if saved_best else ''}"
            )
    finally:
        env.close()

    # Persist training log
    with open(results_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(episode_rows[0].keys()))
        writer.writeheader()
        writer.writerows(episode_rows)

    agent.save(best_path)  # also keep the final weights there
    print(f"\nModel saved to {best_path}")
    print(f"Training log saved to {results_path}")

    # Simple reward plot
    try:
        rewards = [r["total_reward"] for r in episode_rows]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(range(1, len(rewards) + 1), rewards, marker="o", ms=3)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total reward")
        ax.set_title("DQN training progress")
        ax.grid(True)
        fig.tight_layout()
        plot_path = best_path.parent / "training_plot.png"
        fig.savefig(plot_path, dpi=120)
        plt.close(fig)
        print(f"Reward plot saved to {plot_path}")
    except Exception as exc:  # plotting is optional
        print(f"Could not create plot: {exc}")


if __name__ == "__main__":
    main()