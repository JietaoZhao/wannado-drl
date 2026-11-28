"""Inactive actions stay infeasible throughout Bellman updates, for every finite Q."""

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wannado.drl import (
    C51Config,
    DoubleDQNConfig,
    DQNConfig,
    DuelingDQNConfig,
    train_c51,
    train_double_dqn,
    train_dqn,
    train_dueling_dqn,
)
from wannado.drl.core.algo_helpers import sample_batched_eps_greedy_q
from wannado.drl.core.obs_spec import vector_obs_spec


def test_shared_greedy_excludes_masked_action_for_large_negative_q():
    env = SimpleNamespace(num_envs=2, obs_spec=vector_obs_spec(2), action_dim=2)
    scores = np.tile([-2e9, 3], (2, 1)).astype(np.float32)
    acts = sample_batched_eps_greedy_q(
        torch.nn.Identity(),
        scores,
        np.array([[True, False], [False, False]]),
        env=env,
        eps=0.0,
        rng=np.random.default_rng(1),
        device=torch.device("cpu"),
    )
    np.testing.assert_array_equal(acts, [0, 1])


@pytest.mark.parametrize(
    ("train", "cfg"),
    [(train_dqn, DQNConfig), (train_double_dqn, DoubleDQNConfig), (train_dueling_dqn, DuelingDQNConfig)],
)
def test_bellman_target_excludes_forbidden_extreme_q(train, cfg, monkeypatch):
    module = importlib.import_module(train.__module__)
    monkeypatch.setattr(module, "run_value_based_loop", lambda *args, **kwargs: kwargs["loss_fn"])
    loss_fn = train(None, cfg(gamma=1.0))
    q = torch.tensor([[-2e9, 3.0]])
    loss, _ = loss_fn(
        torch.nn.Identity(),
        torch.nn.Identity(),
        q,
        torch.tensor([0]),
        torch.zeros(1),
        q,
        torch.zeros(1),
        torch.tensor([[True, False]]),
    )
    assert loss.item() == 0


def test_c51_projects_legal_distribution_for_large_negative_support(monkeypatch):
    class TwoAtom:
        atoms = torch.tensor([-3e9, -2e9])

        def get_q_values(self, obs):
            return self.atoms[None, :]

        def get_probs(self, obs):
            return torch.eye(2).unsqueeze(0)

        def get_logits(self, obs):
            return 30 * self.get_probs(obs)

    module = importlib.import_module(train_c51.__module__)
    monkeypatch.setattr(module, "run_value_based_loop", lambda *args, **kwargs: kwargs["loss_fn"])
    loss_fn = train_c51(None, C51Config(gamma=1.0, n_atoms=2, v_min=-3e9, v_max=-2e9))
    loss, _ = loss_fn(
        TwoAtom(),
        TwoAtom(),
        None,
        torch.tensor([0]),
        torch.zeros(1),
        None,
        torch.zeros(1),
        torch.tensor([[True, False]]),
    )
    assert loss.item() < 1e-6
