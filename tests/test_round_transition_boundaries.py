"""Truncation must preserve the feasible actions of the actual successor state."""

import gymnasium as gym
import numpy as np
import pytest

from wannado.drl import C51Config, DQNConfig, train_c51, train_dqn
from wannado.drl.core.buffers import ReplayBuffer
from wannado.drl.core.wrappers import UniversalGymAdapter


class MaskedHorizon(gym.Env):
    observation_space = gym.spaces.Box(0, 2, (1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.array([0.0], np.float32), {"action_mask": np.array([True, False])}

    def step(self, action):
        assert action == 0
        return np.array([2.0], np.float32), 1.0, False, True, {"action_mask": np.array([False, True])}


@pytest.mark.parametrize("num_envs", [1, 2])
def test_masked_dqn_replays_truncated_successor(num_envs, monkeypatch):
    stored = []
    original = ReplayBuffer.add_batch

    def capture(self, *args, **kwargs):
        offset = self.ptr
        count = original(self, *args, **kwargs)
        idx = np.arange(offset, offset + count) % self.capacity
        stored.append((self.next_obs[idx].copy(), self.terminateds[idx].copy(), self.next_action_masks[idx].copy()))
        return count

    monkeypatch.setattr(ReplayBuffer, "add_batch", capture)
    train_dqn(
        MaskedHorizon,
        DQNConfig(
            num_envs=num_envs,
            total_timesteps=num_envs * 2,
            batch_size=1,
            buffer_size=8,
            learning_starts=1,
            eval_episodes=1,
            device="cpu",
        ),
    )
    assert len(stored) == 2
    for observations, terminateds, masks in stored:
        np.testing.assert_array_equal(observations, np.full((num_envs, 1), 2.0))
        np.testing.assert_array_equal(terminateds, np.zeros(num_envs))
        np.testing.assert_array_equal(masks, np.tile([False, True], (num_envs, 1)))


def test_single_slot_vector_adapter_evaluates_final_observation():
    if not hasattr(gym.vector, "AutoresetMode"):
        pytest.skip("Explicit Gymnasium autoreset modes require Gymnasium >= 1.1")
    raw = gym.vector.SyncVectorEnv([MaskedHorizon], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    env = UniversalGymAdapter(raw)
    try:
        env.reset()
        obs, _, term, trunc, info = env.step(0)
        assert trunc and not term
        np.testing.assert_array_equal(obs, [2.0])
        np.testing.assert_array_equal(info["action_mask"], [False, True])
    finally:
        raw.close()


@pytest.mark.parametrize("batch_size", [1, 2, 5])
def test_overwriting_replay_without_cost_zeros_previous_cost(batch_size):
    replay = ReplayBuffer(4, 1, 1, track_costs=True)
    for _ in range(7):
        replay.add([0.0], [0.0], 0.0, [0.0], False, cost=15.0)
    obs = np.ones((batch_size, 1), np.float32)
    replay.add_batch(obs, obs, np.ones(batch_size), obs, np.zeros(batch_size))
    assert np.all(replay.costs[replay.rewards == 1] == 0.0)


@pytest.mark.parametrize(
    ("n_atoms", "v_min", "v_max"), [(1, -1.0, 1.0), (5, 2.0, 2.0), (5, 5.0, 1.0), (5, -np.inf, 1.0), (5, 0.0, np.nan)]
)
def test_c51_rejects_invalid_categorical_support(n_atoms, v_min, v_max):
    with pytest.raises(ValueError, match="n_atoms|v_min"):
        train_c51(
            MaskedHorizon,
            C51Config(
                n_atoms=n_atoms,
                v_min=v_min,
                v_max=v_max,
                total_timesteps=1,
                buffer_size=8,
                eval_episodes=1,
                device="cpu",
            ),
        )
