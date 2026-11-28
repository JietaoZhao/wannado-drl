import gymnasium as gym
import numpy as np
import pytest

from wannado.drl.safety.sim2real import Sim2RealPerturbation, Sim2RealWrapper, evaluate_sim2real_envelope


class BoundedEnv(gym.Env):
    action_space = gym.spaces.Box(1., np.inf, shape=(1,), dtype=np.float32)
    observation_space = gym.spaces.Dict({"x": gym.spaces.Box(0., 1., shape=(1,), dtype=np.float32)})

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.reward = float(self.np_random.random())
        return {"x": np.zeros(1, np.float32)}, {}

    def step(self, action):
        assert self.action_space.contains(action)
        return {"x": np.ones(1, np.float32)}, self.reward, True, False, {}


def test_bounded_sensor_noise_and_one_sided_delayed_action():
    env = Sim2RealWrapper(BoundedEnv(), Sim2RealPerturbation("noisy", obs_noise_std=100., action_delay_steps=1))
    obs, _ = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    obs, *_ = env.step(np.array([2.], np.float32))
    assert env.observation_space.contains(obs)


def test_identical_scenarios_compare_paired_reset_seeds():
    scenarios = [Sim2RealPerturbation("nominal"), Sim2RealPerturbation("unchanged")]
    report = evaluate_sim2real_envelope(BoundedEnv, lambda o, i: np.array([1.], np.float32),
                                        perturbations=scenarios, num_episodes=4)
    assert report.scenarios[0].mean_return == report.scenarios[1].mean_return
    assert report.worst_case_retention_ratio == 1.


def test_required_cost_cannot_pass_without_measurements():
    report = evaluate_sim2real_envelope(BoundedEnv, lambda o, i: np.array([1.], np.float32), num_episodes=2,
                                        perturbations=[Sim2RealPerturbation("nominal")], cost_limit=0.)
    assert not report.passed
    with pytest.raises(ValueError):
        evaluate_sim2real_envelope(BoundedEnv, lambda o, i: 1, num_episodes=0)


def test_random_baseline_handles_translated_one_sided_box():
    from wannado.drl.mdp.baselines import evaluate_random_baseline

    class Translated(BoundedEnv):
        action_space = gym.spaces.Box(4., np.inf, shape=(1,), dtype=np.float32)

    stats = evaluate_random_baseline(Translated, num_episodes=2, seed=6)
    assert stats.lengths == [1, 1]
