import gymnasium as gym
import numpy as np
import pytest

from wannado.drl.algos.policy_gradient.reinforce_williams1992 import ReinforceConfig, train_reinforce
from wannado.drl.algos.tabular_classic.monte_carlo_sutton2018 import MonteCarloConfig, train_monte_carlo


class ThreeRewards(gym.Env):
    action_space = gym.spaces.Discrete(1)
    observation_space = gym.spaces.Box(0., 1., shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self.n = 0
        return np.zeros(1, np.float32), {}

    def step(self, action):
        self.n += 1
        return np.zeros(1, np.float32), 1., self.n == 3, False, {}


def test_budget_cutoff_is_not_an_extra_monte_carlo_return():
    result = train_monte_carlo(ThreeRewards, MonteCarloConfig(total_timesteps=4, gamma=1., alpha=None, eval_episodes=1))
    assert result.total_timesteps == 4
    assert next(iter(result.model.values()))[0] == 3
    assert [row["episode_return"] for row in result.learning_curve] == [3]


@pytest.mark.parametrize("baseline", [True, False])
def test_reinforce_logs_only_environment_delimited_episodes(baseline):
    config = ReinforceConfig(total_timesteps=4, use_baseline=baseline, device="cpu", eval_episodes=1)
    result = train_reinforce(ThreeRewards, config)
    assert [row["episode_return"] for row in result.learning_curve] == [3]
