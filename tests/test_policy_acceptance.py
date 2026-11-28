import hashlib
import json
from pathlib import Path

import pytest

from wannado.drl.audit.policy_acceptance import run_policy_acceptance

INTERFACE = """
import gymnasium as gym
import torch

task_name = "cart stabilizer"
def make_env():
    return gym.make("CartPole-v1", max_episode_steps=120)

class Controller(torch.nn.Module):
    def forward(self, obs):
        margin = obs[..., 2] + 0.22 * obs[..., 3]
        return torch.stack([-margin, margin], dim=-1)

def make_policy():
    return Controller()

def heuristic_fn(obs, info):
    return int(obs[2] > 0)
"""


def test_paired_external_torch_policy_and_control_evidence(tmp_path: Path):
    path = tmp_path / "interface.py"
    path.write_text(INTERFACE)
    report = run_policy_acceptance(path, episodes=3)
    assert report["passed"], report
    assert report["summary"]["episodes_evaluated"] == 9
    assert report["policy"]["backend"].startswith("torch_module:")
    assert report["interface"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["protocol"]["scope"] == "fixed_policy_environment_evaluation"
    episode_ids = []
    for row in report["runs"]:
        assert row["policy_mean_return"] > row["random_mean_return"]
        assert row["policy_mean_return"] >= row["heuristic_mean_return"]
        episode_ids.extend(range(row["episode_seed_start"], row["episode_seed_start"] + row["episodes"]))
    assert len(set(episode_ids)) == 9
    assert json.loads(json.dumps(report, allow_nan=False))["passed"]


def test_existing_interface_below_control_is_rejected(tmp_path: Path):
    path = tmp_path / "existing.py"
    path.write_text(
        INTERFACE
        + """
from wannado.drl.workspace.lab_manager import EnvInterface
factory = make_env
del make_env
def load_env_interface():
    return EnvInterface(env_or_factory=factory, heuristic_fn=heuristic_fn)
def make_policy():
    return lambda obs: 0
"""
    )
    report = run_policy_acceptance(path, episodes=3)
    assert not report["passed"]
    assert "below_heuristic_baseline" in report["red_flags"]
    assert any(not row["passed"] and row["red_flags"] for row in report["runs"])
    assert report["recommendations"]


@pytest.mark.parametrize("seeds,episodes", [((1, 1, 2), 2), ((), 2), ((1, 2), 2), ((1, 2, 3), 0)])
def test_invalid_protocol_rejected_before_execution(seeds, episodes):
    with pytest.raises(ValueError):
        run_policy_acceptance("never-imported.py", seeds=seeds, episodes=episodes)


def test_missing_heuristic_stays_unmeasured(tmp_path: Path):
    path = tmp_path / "interface.py"
    path.write_text(INTERFACE + "\ndel heuristic_fn\n")
    report = run_policy_acceptance(path, episodes=2)
    assert report["passed"]
    assert not report["protocol"]["heuristic_supplied"]
    assert all(row["heuristic_mean_return"] is None for row in report["runs"])


def test_missing_checkpoints_explain_the_source(tmp_path: Path):
    path = tmp_path / "interface.py"
    path.write_text(INTERFACE)
    with pytest.raises(FileNotFoundError, match="missing.zip"):
        run_policy_acceptance(path, policy_path=tmp_path / "missing.zip")


def test_existing_simulator_module_next_to_interface(tmp_path: Path):
    (tmp_path / "customer_cart_plant.py").write_text(INTERFACE)
    path = tmp_path / "contract.py"
    path.write_text("from customer_cart_plant import make_env, make_policy, heuristic_fn\n")
    assert run_policy_acceptance(path, episodes=2)["passed"]


def test_never_ending_simulator_fails_the_real_preflight(tmp_path: Path):
    path = tmp_path / "interface.py"
    path.write_text(
        INTERFACE
        + """
class NeverDone(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, False, False, info
def make_env():
    return NeverDone(gym.make("CartPole-v1"))
"""
    )
    with pytest.raises(ValueError, match="max_episode_steps=7"):
        run_policy_acceptance(path, episodes=2, max_episode_steps=7)


def test_normalization_and_environment_input_identity(tmp_path: Path):
    path = tmp_path / "interface.py"
    path.write_text(
        INTERFACE
        + """
import numpy as np
from gymnasium import spaces
reward_unit = "balanced_steps"
environment_files = ["calibration.txt"]
class Offset(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32)
    def observation(self, obs):
        return obs + 37.0
def make_env():
    return Offset(gym.make("CartPole-v1", max_episode_steps=120))
def heuristic_fn(obs, info):
    return int(obs[2] > 37.0)
"""
    )
    asset = tmp_path / "calibration.txt"
    asset.write_text("sensor v1")
    stats = tmp_path / "frozen.json"
    stats.write_text(json.dumps({"mean": [37] * 4, "var": [1] * 4, "epsilon": 1e-8, "clip_obs": 10}))
    raw = run_policy_acceptance(path, episodes=3)
    assert not raw["passed"]
    scaled = run_policy_acceptance(path, episodes=3, normalization_path=stats)
    assert scaled["passed"], scaled
    assert scaled["protocol"]["reward_unit"] == "balanced_steps"
    assert scaled["policy"]["preprocessing_sha256"] == hashlib.sha256(stats.read_bytes()).hexdigest()
    assert all(row["policy_returns"] == [120.0] * 3 for row in scaled["runs"])
    assert scaled["protocol"]["environment_sha256"] == raw["protocol"]["environment_sha256"]
    asset.write_text("sensor v2")
    changed = run_policy_acceptance(path, episodes=3, normalization_path=stats)
    assert changed["protocol"]["environment_sha256"] != scaled["protocol"]["environment_sha256"]
    stats.write_text(json.dumps({"mean": [37], "var": [1], "epsilon": 1e-8, "clip_obs": 10}))
    with pytest.raises(ValueError, match="shape"):
        run_policy_acceptance(path, episodes=3, normalization_path=stats)


@pytest.mark.parametrize("var", [[-1.0], [float("nan")], [float("inf")]])
def test_invalid_frozen_statistics_are_refused(tmp_path, var):
    from wannado.drl.audit.policy_normalization import load_frozen_normalization

    stats = tmp_path / "frozen.json"
    stats.write_text(json.dumps({"var": var, "mean": [0], "epsilon": 1e-8, "clip_obs": 10}))
    with pytest.raises(ValueError, match="variance"):
        load_frozen_normalization(stats)


def test_successive_customer_projects_with_same_lazy_module_name(tmp_path):
    for name in ("plant_a", "plant_b"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "my_control_plant.py").write_text(INTERFACE + f"\ntask={name!r}\n")
        path = directory / "main.py"
        path.write_text(f"""
def make_policy():
    from my_control_plant import make_policy, task
    assert task == {name!r}
    return make_policy()
def make_env():
    from my_control_plant import make_env
    return make_env()
""")
        assert run_policy_acceptance(path, episodes=2)["passed"]
