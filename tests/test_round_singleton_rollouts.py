"""On-policy updates use valid singleton samples and normalize larger valid batches."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from wannado.drl import (
    CVaRPPOConfig,
    PPOConfig,
    PPOGRUConfig,
    PPOLagrangianConfig,
    TRPOConfig,
    train_cvar_ppo,
    train_ppo,
    train_ppo_gru,
    train_ppo_lagrangian,
    train_trpo,
)


class FixedEpisode(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.ones(1, dtype=np.float32), {}

    def step(self, action):
        return np.ones(1, dtype=np.float32), 1.0, True, False, {"cost": 1.0}


@pytest.mark.parametrize(
    ("train", "cfg"),
    [
        (train_ppo, PPOConfig(n_steps=1, minibatch_size=1)),
        (train_ppo_gru, PPOGRUConfig(n_steps=1)),
        (train_ppo_lagrangian, PPOLagrangianConfig(n_steps=1, minibatch_size=1)),
        (train_cvar_ppo, CVaRPPOConfig(n_steps=1, minibatch_size=1)),
        (train_trpo, TRPOConfig(n_steps=1)),
    ],
)
def test_singleton_rollouts_consume_budget_and_train(train, cfg):
    cfg.total_timesteps = 3
    cfg.eval_episodes = 1
    cfg.device = "cpu"
    result = train(FixedEpisode, cfg)
    assert result.total_timesteps == cfg.total_timesteps
    assert result.train_diagnostics["mean_entropy"] > 0.0
    assert all(torch.isfinite(p).all() for p in result.model.parameters())


def test_gru_normalizes_constant_advantages_across_valid_transitions():
    # Equal current values, rewards and true terminations yield identical advantages.
    # Without an entropy bonus or policy advantage, the actor head gets no update.
    def train(epochs):
        cfg = PPOGRUConfig(
            total_timesteps=3, n_steps=3, update_epochs=epochs, eval_episodes=1, ent_coef=0.0, seed=8, device="cpu"
        )
        return train_ppo_gru(FixedEpisode, cfg).model.actor

    before = train(0)
    after = train(1)
    for initial, updated in zip(before.parameters(), after.parameters(), strict=True):
        torch.testing.assert_close(initial, updated, atol=1e-8, rtol=0.0)
