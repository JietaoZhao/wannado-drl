"""An episode-level cost constraint is measured over completed episodes."""

import gymnasium as gym
import numpy as np
import pytest

from wannado.drl import PPOLagrangianConfig, train_ppo_lagrangian


class SixStepCosts(gym.Env):
    observation_space = gym.spaces.Box(0, 6, (1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return np.array([0], dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        return np.array([self.t], dtype=np.float32), 0.0, self.t == 6, False, {"cost": 1.0}


@pytest.mark.parametrize(("steps", "expected_lambda"), [(4, 0.5), (8, 0.75)])
def test_ppo_dual_uses_only_complete_episode_costs(steps, expected_lambda):
    config = PPOLagrangianConfig(
        total_timesteps=steps,
        n_steps=4,
        update_epochs=1,
        minibatch_size=4,
        init_lambda=0.5,
        lagrange_lr=0.25,
        cost_limit=5.0,
        eval_episodes=1,
        device="cpu",
    )
    result = train_ppo_lagrangian(SixStepCosts, config)
    assert result.train_diagnostics["final_lagrange_lambda"] == pytest.approx(expected_lambda)
