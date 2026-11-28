"""For one-step episodes, PPO's risk-shaped reward equals the empirical utility."""

import gymnasium as gym
import numpy as np
import pytest

from wannado.drl import CVaRPPOConfig, train_cvar_ppo
from wannado.drl.core.buffers import RolloutBuffer


class KnownPayoff(gym.Env):
    observation_space = gym.spaces.Box(0, 1, (1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.payoff = (0.0, 4.0, 10.0)[seed % 3]
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(1, dtype=np.float32), self.payoff, True, False, {}


@pytest.mark.parametrize(
    ("alpha", "mix", "expected"),
    [(1.0, 0.0, [0.0, 4.0, 10.0]), (0.5, 0.0, [-4.0, 4.0, 4.0]), (0.5, 0.25, [-3.0, 4.0, 5.5])],
)
def test_cvar_policy_reward_matches_empirical_utility(alpha, mix, expected, monkeypatch):
    observed = []
    original = RolloutBuffer.compute_returns_and_advantage

    def capture(self, *args, **kwargs):
        observed.extend(self.rewards[: self.ptr].ravel())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RolloutBuffer, "compute_returns_and_advantage", capture)
    train_cvar_ppo(
        KnownPayoff,
        CVaRPPOConfig(
            total_timesteps=3,
            num_envs=3,
            n_steps=1,
            update_epochs=0,
            gamma=1.0,
            cvar_alpha=alpha,
            mean_mix=mix,
            nu_ema=1.0,
            seed=0,
            device="cpu",
            eval_episodes=1,
        ),
    )
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-6)
