import gymnasium as gym
import numpy as np
import pytest

from wannado.drl.audit.preflight import preflight_env
from wannado.drl.audit.probes import run_marl_probes, run_mdp_probes


class DeadlockedTeam:
    possible_agents = ("one", "two")

    def observation_space(self, agent):
        return gym.spaces.Box(0., 1., shape=(1,), dtype=np.float32)

    def action_space(self, agent):
        return gym.spaces.Discrete(2)

    def reset(self, seed=None):
        obs = {a: np.zeros(1, np.float32) for a in self.possible_agents}
        return obs, {"action_masks": {"one": [0, 0], "two": [1, 1]}}

    def step(self, actions):
        raise AssertionError("The environment cannot step when one agent has no legal action.")


class DeadlockedDict(gym.Env):
    observation_space = gym.spaces.Dict({"x": gym.spaces.Box(0., 1., shape=(1,), dtype=np.float32)})
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return {"x": np.zeros(1, np.float32)}, {"action_mask": [0, 0]}

    def step(self, action):
        raise AssertionError("The environment cannot step when there is no legal action.")


@pytest.mark.parametrize("factory,probe", [(DeadlockedTeam, run_marl_probes), (DeadlockedDict, run_mdp_probes)])
def test_probe_reports_deadlock_before_stepping(factory, probe):
    report = probe(factory())
    assert not report.ok and report.mask_deadlock_steps == 1
    assert report.probed_transitions == 0


@pytest.mark.parametrize("factory", [DeadlockedTeam, DeadlockedDict])
def test_preflight_reports_infeasible_mask_without_stepping(factory):
    report = preflight_env(factory, probe_steps=16)
    assert not report.ok and any("mask" in message for message in report.errors)
    assert report.random_baseline is None
