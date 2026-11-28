import json

import gymnasium as gym
import numpy as np
import pytest

from wannado.drl.audit.action_contract import PolicyActionError
from wannado.drl.audit.external_adapter import wrap_external_policy
from wannado.drl.audit.policy_acceptance import run_policy_acceptance

PLANT = """
import numpy as np
import gymnasium as gym
simulation_only = True
class Servo(gym.Env):
    observation_space = gym.spaces.Box(-1.,1.,(1,),np.float32)
    action_space = gym.spaces.Box(-1.,1.,(1,),np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.i = 0
        self.cost = 0.24 if seed is not None and seed % 5 == 0 else 0.01
        return np.zeros(1,np.float32), {}
    def step(self,action):
        assert self.action_space.contains(action)
        self.i += 1
        reward=1.0-abs(float(action[0])-0.3)
        return np.zeros(1,np.float32),reward,False,self.i==8,{"cost":self.cost}
def make_env(): return Servo()
def make_policy(): return lambda obs: np.array([0.3],np.float32)
def heuristic_fn(obs,info): return np.zeros(1,np.float32)
"""


def test_stress_runs_five_measured_scenarios_on_the_fixed_candidate(tmp_path):
    interface = tmp_path / "factory.py"
    interface.write_text(PLANT)
    r = run_policy_acceptance(interface, stress=True, cost_limit=2.0, episodes=4)
    assert r["passed"], r
    pressure = r["stress"]
    assert not pressure["hardware_tested"] and pressure["passed"]
    assert len(pressure["runs"]) == 3
    for row in pressure["runs"]:
        assert len(row["scenarios"]) == 5 and row["passed"]
        assert all(
            s["cost_steps"] == s["observed_steps"] == 32 and s["max_episode_cost"] <= 2.0 for s in row["scenarios"]
        )
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize(
    "mutation,limit,flag",
    [
        ('{"cost":self.cost}', 1.0, "stress_episode_cost_exceeded"),
        ('({"cost":self.cost} if self.i<8 else {})', 2.0, "stress_cost_coverage_incomplete"),
        ('{"cost":float("nan")}', 2.0, "incomplete_or_nonfinite_episode_evidence"),
    ],
)
def test_cost_gate_rejects_peaks_and_missing_evidence(tmp_path, mutation, limit, flag):
    interface = tmp_path / "factory.py"
    interface.write_text(PLANT.replace('{"cost":self.cost}', mutation))
    r = run_policy_acceptance(interface, stress=True, cost_limit=limit, episodes=4)
    assert not r["passed"] and flag in r["red_flags"], r
    if flag == "stress_cost_coverage_incomplete":
        assert r["stress"]["runs"][0]["scenarios"][0]["max_episode_cost"] is None


@pytest.mark.parametrize(
    "settings,limit,flag", [("", 2.0, "stress_simulator_undeclared"), ("", None, "stress_simulator_undeclared")]
)
def test_stress_requires_declaration_and_cost_budget_before_opening_env(tmp_path, settings, limit, flag):
    path = tmp_path / "missing.py"
    path.write_text(settings + "\ndef make_env(): raise AssertionError('must never open')\n")
    report = run_policy_acceptance(path, stress=True, cost_limit=limit)
    assert not report["passed"] and flag in report["red_flags"]


@pytest.mark.parametrize("command", ["np.array([100.])", "np.array([[0.3]])", "np.array([np.nan])"])
def test_rejected_raw_command_never_reaches_simulator(tmp_path, command):
    path = tmp_path / "contract.py"
    path.write_text(PLANT.replace("np.array([0.3],np.float32)", command))
    report = run_policy_acceptance(path, episodes=3)
    assert not report["passed"]
    assert all(
        not s["raw_actions_valid"] and s["episodes"] == 0 and s["policy_mean_return"] is None for s in report["runs"]
    )
    assert "policy_action_contract_violation" in report["red_flags"]


def test_discrete_mask_and_integrality_precede_formatting():
    env = gym.make("CartPole-v1")
    try:
        for action in (1.5, 1, 2):
            policy = wrap_external_policy(lambda _x, *, selected=action: selected, env, strict_actions=True)
            with pytest.raises(PolicyActionError):
                policy(np.zeros(4), {"action_mask": [True, False]})
    finally:
        env.close()


def test_native_multidiscrete_vectors_and_joint_mask():
    env = gym.Env()
    env.observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
    env.action_space = gym.spaces.MultiDiscrete([2, 3])
    good = wrap_external_policy(lambda _obs: np.array([1, 2]), env, strict_actions=True)
    assert good(np.zeros(1)) == 5
    with pytest.raises(PolicyActionError, match="masked"):
        good(np.zeros(1), {"action_mask": [1, 1, 1, 1, 1, 0]})
    malformed = wrap_external_policy(lambda x: np.array([1, 0.5]), env, strict_actions=True)
    with pytest.raises(PolicyActionError, match="integral"):
        malformed(np.zeros(1))


def test_return_only_stress_makes_no_cost_claim(tmp_path):
    path = tmp_path / "plant.py"
    path.write_text(PLANT.replace('{"cost":self.cost}', "{}"))
    report = run_policy_acceptance(path, stress=True, episodes=3)
    assert report["passed"] and report["stress"]["thresholds"]["max_episode_cost"] is None
    assert all(
        s["mean_cost"] is None and s["cost_steps"] == 0 for r in report["stress"]["runs"] for s in r["scenarios"]
    )


def test_applied_actuator_gain_can_block_a_nominal_pass(tmp_path):
    path = tmp_path / "plant.py"
    path.write_text(PLANT.replace("1.0-abs(float(action[0])-0.3)", "float(abs(float(action[0])-0.3)<0.04)"))
    report = run_policy_acceptance(path, stress=True, cost_limit=2.0, episodes=4)
    assert all(row["passed"] for row in report["runs"])
    assert not report["passed"] and "sim2real_degradation_exceeds_threshold" in report["red_flags"]
    for seed in report["stress"]["runs"]:
        assert next(s for s in seed["scenarios"] if s["name"] == "actuator_gain_and_deadzone")["mean_return"] == 0.
