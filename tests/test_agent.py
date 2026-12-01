"""Unit tests for the DQN agent (and a guarded SUMO environment smoke test)."""

import shutil

import numpy as np
import pytest
import torch

from config import ACTION_SIZE, STATE_SIZE
from agent.dqn_agent import DQNAgent
from agent.replay_buffer import ReplayBuffer


def test_dqn_output_shape():
    agent = DQNAgent()
    state = np.zeros((STATE_SIZE,), dtype=np.float32)
    action, q = agent.predict(state)
    assert action in range(ACTION_SIZE)
    assert q.shape == (ACTION_SIZE,)


def test_dqn_save_load_roundtrip(tmp_path):
    agent = DQNAgent()
    path = tmp_path / "model.pth"
    agent.save(path)

    loaded = DQNAgent()
    loaded.load(path)
    state = np.random.rand(STATE_SIZE).astype(np.float32)
    a1, _ = agent.predict(state)
    a2, q2 = loaded.predict(state)
    assert a1 == a2
    assert q2.shape == (ACTION_SIZE,)


def test_replay_buffer_sample():
    buf = ReplayBuffer(capacity=100)
    for i in range(20):
        buf.push(np.zeros(STATE_SIZE), 1, 1.0, np.zeros(STATE_SIZE), False)
    assert len(buf) == 20
    sample = buf.sample(5)
    assert len(sample) == 5


def test_replay_does_not_train_with_small_memory():
    agent = DQNAgent(batch_size=16)
    for _ in range(5):
        agent.remember(np.zeros(STATE_SIZE), 0, 0.0, np.zeros(STATE_SIZE), False)
    assert agent.replay() is None


SUMO_AVAILABLE = shutil.which("sumo") is not None


@pytest.mark.skipif(not SUMO_AVAILABLE, reason="SUMO not installed")
def test_environment_smoke():
    from agent.environment import SumoTrafficEnvironment

    env = SumoTrafficEnvironment(decision_interval=2, max_steps=8)
    try:
        state = env.reset(seed=1)
        assert state.shape == (STATE_SIZE,)
        for _ in range(3):
            next_state, reward, done, info = env.step(0)
            assert next_state.shape == (STATE_SIZE,)
            assert isinstance(reward, float)
            assert not done
        summary = env.finish_episode()
        assert "throughput" in summary
    finally:
        env.close()