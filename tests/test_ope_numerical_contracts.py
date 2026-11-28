"""Small analytic oracles for offline estimates and seed-level uncertainty."""
import numpy as np
import pytest

from wannado.drl.core import offline_risk as risk
from wannado.drl.core.utils import probability_of_improvement
from wannado.drl.core.wrappers import OfflineTransitionDataset


def dataset(rewards, terminals, behavior_probs=None, **extra):
    n = len(rewards)
    return OfflineTransitionDataset.from_arrays(
        np.arange(n), np.zeros(n, dtype=int), rewards, np.arange(1, n + 1),
        terminals, action_dim=2, behavior_probs=behavior_probs, extra=extra,
    )


def choose_zero(obs, info):
    return 0


def zero_fqe(ds, *args, **kwargs):
    values = np.zeros(len(ds))
    return np.zeros(len(risk._split_dataset_episodes(ds))), values, values, values, 0.0


def test_wdr_absorbing_trajectory_has_continuing_denominator(monkeypatch):
    ds = dataset([0, 0, 10], [1, 0, 1], [0.95] * 3)
    monkeypatch.setattr(risk, "_fit_fqe_models", zero_fqe)
    result = risk.evaluate_offline_wdr(ds, choose_zero, gamma=1.0)
    assert result["wdr_return"] == pytest.approx(5.0)


def test_wdr_bootstrap_recomputes_denominator(monkeypatch):
    # Two one-step trajectories. Each homogeneous resample yields its own reward.
    ds = dataset([0, 10], [1, 1], [0.95, 0.475])
    monkeypatch.setattr(risk, "_fit_fqe_models", zero_fqe)
    result = risk.evaluate_offline_wdr(ds, choose_zero)
    assert result["wdr_return"] == pytest.approx(20.0 / 3)
    assert result["wdr_ci_high"] == pytest.approx(10.0)


def test_wis_retains_relative_long_trajectory_likelihood():
    n = 100
    ds = dataset([0] * (2 * n - 1) + [1], ([0] * (n - 1) + [1]) * 2, [0.475] * n + [0.2375] * n)
    result = risk.evaluate_offline_wis(ds, choose_zero, gamma=1.0)
    assert result["wis_return"] == pytest.approx(1.0 / (1.0 + 2.0 ** -n))
    assert result["effective_sample_size"] == pytest.approx(1.0)


def test_episode_boundaries_use_truncation_and_do_not_invent_resets():
    ds = dataset([0] * 54, [0] * 54, truncateds=[0] * 52 + [1, 0])
    assert [len(ep) for ep in risk._split_dataset_episodes(ds)] == [53, 1]


def test_cvar_fractional_tail_mass():
    assert risk.compute_cvar([0, 10, 20], alpha=0.5) == pytest.approx(10 / 3)


@pytest.mark.parametrize(("scores_a", "scores_b"), [([2], [1]), ([2], [1, 1])])
def test_single_seed_does_not_establish_significance(scores_a, scores_b):
    result = probability_of_improvement(scores_a, scores_b)
    assert (result["prob"], result["ci_low"], result["ci_high"], result["significant"]) == (1, 0, 1, 0)


def test_invalid_seed_is_not_counted_as_loss():
    with pytest.raises(ValueError, match="finite"):
        probability_of_improvement([np.nan, np.nan], [1.0, 1.0])


def test_mismatched_transition_rows_rejected():
    with pytest.raises(ValueError, match="rewards"):
        OfflineTransitionDataset.from_arrays([0, 1], [0, 0], [1], [1, 2], [0, 1])


def test_pickle_dependent_dataset_extra_rejected_before_write(tmp_path):
    ds = dataset([1], [1], annotations=np.asarray([object()], dtype=object))
    path = tmp_path / "unsafe.npz"
    with pytest.raises(ValueError, match="object"):
        ds.save(path)
    assert not path.exists()


def test_minari_missing_final_observation_rejected():
    from types import SimpleNamespace

    episode = SimpleNamespace(observations={"x": np.ones((2, 2))}, actions=[0, 0], rewards=[1, 2])
    with pytest.raises(ValueError, match="observations"):
        OfflineTransitionDataset.from_minari([episode])


def test_d4rl_timeout_without_successor_rejected():
    with pytest.raises(ValueError, match="next_observations"):
        OfflineTransitionDataset.from_d4rl({
            "observations": [[1], [99]], "actions": [0, 0], "rewards": [1, 1],
            "terminals": [0, 1], "timeouts": [1, 0],
        })
