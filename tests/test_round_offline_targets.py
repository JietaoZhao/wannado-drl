"""Offline learners keep feasibility attached to its state and reject contradictory rows."""

import numpy as np
import pytest
import torch

from wannado.drl import CQLConfig, IQLConfig, OfflineTransitionDataset, train_cql, train_iql_offline
from wannado.drl.core.networks import QNetwork


def two_rows(**extra):
    return OfflineTransitionDataset.from_arrays(
        np.zeros((2, 1)), [0, 0], [0.0, 0.0], np.ones((2, 1)), [False, False], action_dim=2, is_discrete=True, **extra
    )


@pytest.mark.parametrize(("train", "cfg"), [(train_cql, CQLConfig), (train_iql_offline, IQLConfig)])
def test_offline_rejects_logged_action_forbidden_by_recorded_mask(train, cfg):
    ds = two_rows(action_masks=[[False, True], [True, True]])
    with pytest.raises(ValueError, match="recorded action|logged action"):
        train(ds, cfg(num_grad_steps=1, batch_size=2, device="cpu"))


@pytest.mark.parametrize(("next_mask", "expected_target"), [(None, 1.0), ([True, False], 0.0), ([False, True], 1.0)])
def test_cql_bellman_uses_only_successor_mask(next_mask, expected_target, monkeypatch):
    original = QNetwork.__init__

    def fixed_q(self, *args, **kwargs):
        original(self, *args, **kwargs)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.zero_()
            self.net[-1].bias[1] = 2.0

    monkeypatch.setattr(QNetwork, "__init__", fixed_q)
    ds = two_rows(
        action_masks=[[True, False]] * 2, next_action_masks=[next_mask] * 2 if next_mask is not None else None
    )
    result = train_cql(ds, CQLConfig(num_grad_steps=1, batch_size=2, gamma=0.5, normalize_obs=False, device="cpu"))
    assert result.learning_curve[0]["td_loss"] == pytest.approx(expected_target**2)


@pytest.mark.parametrize(
    ("key", "value"),
    [("expectile", -0.5), ("expectile", 1.5), ("expectile", np.nan), ("max_awr_weight", -1.0), ("awr_beta", np.inf)],
)
def test_iql_rejects_invalid_objective_parameters(key, value):
    config = IQLConfig(num_grad_steps=1, batch_size=2, device="cpu", **{key: value})
    with pytest.raises(ValueError, match=key):
        train_iql_offline(two_rows(), config)
