"""Exact-model, one-step controls for stochastic-target WDR."""
import numpy as np
import pytest
import torch
from torch import nn

from wannado.drl.core import offline_risk as risk
from wannado.drl.core.wrappers import OfflineTransitionDataset


class KnownBanditQ(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, obs):
        return torch.arange(2, device=obs.device, dtype=obs.dtype).expand(len(obs), 2) + 0 * self.anchor


class KnownQuadraticQ(KnownBanditQ):
    def forward(self, obs, action):
        value = action.square() + 0 * self.anchor
        return value, value


def test_wdr_exact_q_integrates_the_epsilon_soft_target(monkeypatch):
    monkeypatch.setattr(risk, "QNetwork", KnownBanditQ)
    ds = OfflineTransitionDataset.from_arrays([0, 0], [0, 1], [0, 1], [0, 0], [1, 1], behavior_probs=[0.5, 0.5])
    result = risk.evaluate_offline_wdr(ds, lambda obs, info: 0, gamma=0, num_fqe_steps=1)
    assert result["wdr_return"] == pytest.approx(0.05)


def test_gaussian_wdr_control_accounts_for_variance(monkeypatch):
    monkeypatch.setattr(risk, "TwinQCritic", KnownQuadraticQ)
    # Symmetric unit-variance quadrature integrates E[A²] = 1 exactly.
    density = np.exp(-0.5) / np.sqrt(2 * np.pi)
    ds = OfflineTransitionDataset.from_arrays(
        [0, 0], [[-1.], [1.]], [1, 1], [0, 0], [1, 1], behavior_probs=[density, density],
    )
    result = risk.evaluate_offline_wdr(ds, lambda obs, info: [0.], gamma=0, num_fqe_steps=1)
    assert result["wdr_return"] == pytest.approx(1.0)
