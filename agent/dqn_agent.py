"""DQN agent: network, double policy/target networks, training updates.

The same architecture is used at inference time (recorded-video pipeline) and
during training (SUMO environment), so ``models/dqn_traffic_model.pth`` is
directly loadable by the dashboard manager.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from config import (
    ACTION_SIZE,
    BATCH_SIZE,
    DQN_HIDDEN,
    EPSILON_DECAY,
    EPSILON_MIN,
    EPSILON_START,
    GAMMA,
    LEARNING_RATE,
    MEMORY_SIZE,
    STATE_SIZE,
    TARGET_UPDATE_INTERVAL,
)
from agent.replay_buffer import ReplayBuffer


class TrafficDQN(nn.Module):
    """Multi-layer perceptron mapping a state vector to Q-values per action."""

    def __init__(self, state_size: int, action_size: int, hidden: Optional[List[int]] = None) -> None:
        super().__init__()
        sizes = [state_size] + (hidden or list(DQN_HIDDEN)) + [action_size]
        layers: List[nn.Module] = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class DQNAgent:
    """Standard DQN with an experience-replay buffer and a hard-updated target net."""

    def __init__(
        self,
        state_size: int = STATE_SIZE,
        action_size: int = ACTION_SIZE,
        **overrides,
    ) -> None:
        self.state_size = state_size
        self.action_size = action_size

        self.gamma = overrides.get("gamma", GAMMA)
        self.learning_rate = overrides.get("learning_rate", LEARNING_RATE)
        self.batch_size = overrides.get("batch_size", BATCH_SIZE)
        self.memory_size = overrides.get("memory_size", MEMORY_SIZE)
        self.target_update_interval = int(overrides.get("target_update_interval", TARGET_UPDATE_INTERVAL))
        self.epsilon = overrides.get("epsilon_start", EPSILON_START)
        self.epsilon_min = overrides.get("epsilon_min", EPSILON_MIN)
        self.epsilon_decay = overrides.get("epsilon_decay", EPSILON_DECAY)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = TrafficDQN(state_size, action_size, overrides.get("hidden")).to(self.device)
        self.target_net = TrafficDQN(state_size, action_size, overrides.get("hidden")).to(self.device)
        self._sync_target()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.loss_fn = nn.MSELoss()
        self.memory = ReplayBuffer(self.memory_size)

        self._train_steps = 0
        self.last_loss: Optional[float] = None

    # ==================================================================
    # Inference
    # ==================================================================
    @torch.no_grad()
    def predict(self, state) -> Tuple[int, np.ndarray]:
        """Greedy action + Q-values. Used at inference time."""
        self.policy_net.eval()
        state_t = torch.tensor(np.asarray(state, dtype=np.float32), dtype=torch.float32) \
            .unsqueeze(0).to(self.device)
        q = self.policy_net(state_t).cpu().numpy()[0]
        action = int(np.argmax(q))
        return action, q

    def act(self, state, explore: bool = True) -> int:
        """Epsilon-greedy action selection (training)."""
        if explore and np.random.rand() < self.epsilon:
            return int(np.random.randint(0, self.action_size))
        action, _ = self.predict(state)
        return action

    # ==================================================================
    # Training
    # ==================================================================
    def remember(self, state, action, reward, next_state, done) -> None:
        self.memory.push(state, action, reward, next_state, done)

    def replay(self, batch_size: Optional[int] = None, train: bool = True) -> Optional[float]:
        """Sample a batch and run one gradient step. Returns the loss if trained."""
        if len(self.memory) < (batch_size or self.batch_size):
            return None
        batch = self.memory.sample(batch_size or self.batch_size)

        states = np.array([e[0] for e in batch], dtype=np.float32)
        actions = np.array([e[1] for e in batch], dtype=np.int64)
        rewards = np.array([e[2] for e in batch], dtype=np.float32)
        next_states = np.array([e[3] for e in batch], dtype=np.float32)
        dones = np.array([e[4] for e in batch], dtype=np.float32)

        states = torch.tensor(states).to(self.device)
        next_states = torch.tensor(next_states).to(self.device)
        actions = torch.tensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.tensor(rewards).to(self.device)
        dones = torch.tensor(dones).to(self.device)

        self.policy_net.train()
        current_q = self.policy_net(states).gather(1, actions).squeeze(1)

        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        self._train_steps += 1
        self.last_loss = float(loss.item())

        # Hard target update every TARGET_UPDATE_INTERVAL gradient steps.
        if self._train_steps % self.target_update_interval == 0:
            self._sync_target()

        # Epsilon decay once per gradient step.
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        if train:
            return self.last_loss
        return self.last_loss

    def _sync_target(self) -> None:
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ==================================================================
    # Persistence
    # ==================================================================
    def save(self, path) -> None:
        torch.save(
            {
                "policy_state_dict": self.policy_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "state_size": self.state_size,
                "action_size": self.action_size,
                "epsilon": self.epsilon,
            },
            str(path),
        )

    def load(self, path, map_location=None) -> None:
        data = torch.load(str(path), map_location=map_location or self.device)
        self.policy_net.load_state_dict(data["policy_state_dict"])
        self.target_net.load_state_dict(data["target_state_dict"])
        self.state_size = data.get("state_size", self.state_size)
        self.action_size = data.get("action_size", self.action_size)
        self.epsilon = data.get("epsilon", self.epsilon)
        self.policy_net.eval()