"""Exercise PettingZoo's observation-carried action masks alongside per-agent infos."""

import gymnasium as gym
import numpy as np
import pytest

from wannado.drl import MAPPOConfig, QMIXConfig, VDNConfig, train_mappo, train_qmix, train_vdn


class MaskedTeam:
    possible_agents = ("a", "b")

    def observation_space(self, agent):
        return gym.spaces.Dict(
            {"observation": gym.spaces.Box(0, 1, (1,), dtype=np.float32), "action_mask": gym.spaces.MultiBinary(2)}
        )

    def action_space(self, agent):
        return gym.spaces.Discrete(2)

    def observations(self):
        return {
            a: {
                "observation": np.array([self.t % 2], dtype=np.float32),
                "action_mask": np.eye(2, dtype=np.bool_)[(self.t + i) % 2],
            }
            for i, a in enumerate(self.possible_agents)
        }

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return self.observations(), {a: {} for a in self.possible_agents}

    def step(self, actions):
        for i, agent in enumerate(self.possible_agents):
            assert actions[agent] == (self.t + i) % 2, f"{agent} chose an unavailable action at t={self.t}"
        self.t += 1
        return (
            self.observations(),
            dict.fromkeys(self.possible_agents, 1.0),
            dict.fromkeys(self.possible_agents, self.t == 4),
            dict.fromkeys(self.possible_agents, False),
            {a: {"score": self.t} for a in self.possible_agents},
        )


@pytest.mark.parametrize(
    ("train", "cfg"),
    [
        (
            train_mappo,
            MAPPOConfig(total_timesteps=8, n_steps=4, minibatch_size=2, update_epochs=1, seed=2, eval_episodes=1),
        ),
        (
            train_mappo,
            MAPPOConfig(
                total_timesteps=8,
                n_steps=4,
                minibatch_size=2,
                update_epochs=1,
                share_parameters=False,
                seed=2,
                eval_episodes=1,
            ),
        ),
        (
            train_qmix,
            QMIXConfig(total_timesteps=8, batch_size=2, buffer_size=8, learning_starts=2, seed=2, eval_episodes=1),
        ),
        (
            train_vdn,
            VDNConfig(total_timesteps=8, batch_size=2, buffer_size=8, learning_starts=2, seed=2, eval_episodes=1),
        ),
    ],
)
def test_marl_observation_masks_survive_unrelated_infos(train, cfg):
    result = train(MaskedTeam, cfg)
    assert result.eval_stats.returns == [4.0]


def test_mappo_singleton_rollout_trains_full_budget():
    from unittest.mock import patch

    import torch

    cfg = MAPPOConfig(total_timesteps=4, n_steps=1, minibatch_size=1, update_epochs=1, eval_episodes=1)
    step = torch.optim.Adam.step
    with patch.object(torch.optim.Adam, "step", autospec=True, side_effect=step) as update:
        result = train_mappo(MaskedTeam, cfg)
    assert result.total_timesteps == cfg.total_timesteps
    assert update.call_count == cfg.total_timesteps


@pytest.mark.parametrize(("train", "cfg"), [(train_qmix, QMIXConfig), (train_vdn, VDNConfig)])
def test_marl_q_training_respects_masks_below_old_score_floor(train, cfg, monkeypatch):
    import importlib

    from wannado.drl.core.networks import QNetwork

    original = QNetwork.forward
    monkeypatch.setattr(QNetwork, "forward", lambda self, obs: original(self, obs) - 3e9)
    monkeypatch.setattr(importlib.import_module(train.__module__), "evaluate_marl_episodes", lambda *args, **kwargs: None)
    result = train(MaskedTeam, cfg(eps_start=0.0, eps_end=0.0, total_timesteps=4, learning_starts=1, batch_size=1))
    assert result.total_timesteps == 4
