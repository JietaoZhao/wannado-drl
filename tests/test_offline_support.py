"""Fail-closed confidence and episode-boundary contracts for sparse logs."""
import numpy as np
import pytest

from wannado.drl.audit.preflight import preflight_env
from wannado.drl.core import offline_risk as risk
from wannado.drl.core.utils import bootstrap_iqm_ci, bootstrap_mean_ci, probability_of_improvement
from wannado.drl.core.wrappers import OfflineTransitionDataset


def dataset(rewards, terms, **kwargs):
    n = len(rewards)
    return OfflineTransitionDataset.from_arrays(
        np.arange(n), np.zeros(n, dtype=int), rewards, np.arange(1, n + 1), terms, action_dim=2, **kwargs,
    )


def zero_policy(obs, info):
    return 0


@pytest.mark.parametrize(("fn", "args"), [
    (bootstrap_iqm_ci, ([],)), (bootstrap_mean_ci, ([1, 2],)), (probability_of_improvement, ([2], [1])),
])
@pytest.mark.parametrize("options", [{"ci_level": np.nan}, {"ci_level": 1.5}, {"n_bootstrap": 0}])
def test_bootstrap_options_rejected_even_for_short_inputs(fn, args, options):
    with pytest.raises(ValueError):
        fn(*args, **options)


@pytest.mark.parametrize("estimate", [risk.evaluate_offline_wis, risk.evaluate_offline_fqe, risk.evaluate_offline_wdr])
def test_empty_estimates_reject_missing_evidence(estimate):
    with pytest.raises(ValueError, match="at least one"):
        estimate(dataset([], []), zero_policy)


def test_preflight_and_ope_agree_on_time_limit_boundaries():
    ds = dataset([1, 2, 7], [0, 0, 1], extra={"truncateds": np.array([0, 1, 0])})
    report = preflight_env(ds)
    assert report.random_baseline.returns == [3, 7]


def test_interleaved_subgroup_does_not_create_a_synthetic_trajectory():
    ds = dataset([1, 0, 5, 0], [0, 0, 1, 1], group_labels=["a", "b", "a", "b"], behavior_probs=[.95] * 4)
    result = risk.evaluate_offline_ope(ds, zero_policy, gamma=1, fqe_steps=1)
    assert result["subgroups"]["a"]["wis_return"] == pytest.approx(3)


def test_single_trajectory_cannot_establish_unified_lower_bound():
    with pytest.raises(ValueError, match="two.*episodes"):
        risk.evaluate_offline_ope(dataset([1, 2], [0, 1]), zero_policy, fqe_steps=1)


def test_logged_action_contradicting_mask_rejected():
    ds = dataset([1, 2], [1, 1], action_masks=[[0, 1], [1, 1]], behavior_probs=[0.5, 0.5])
    with pytest.raises(ValueError, match="Logged action"):
        risk.evaluate_offline_wis(ds, lambda obs, info: int(np.flatnonzero(info["action_mask"])[0]))


def test_missing_fourth_seed_cannot_be_hidden_by_three_valid_seeds():
    from wannado.drl.audit.rigor_auditor import audit_drl_rigor
    from wannado.drl.core.types import TrainResult

    runs = [TrainResult("cql", i, 1, 0.0, zero_policy, None, {},
                        train_diagnostics={"ope_wis_return": 1} if i < 3 else {}) for i in range(4)]
    report = audit_drl_rigor(runs, min_seeds=3)
    assert report.checks["multi_seed_count_ok"]
    assert not report.passed
    assert "incomplete_seed_evaluation" in report.red_flags


def test_report_cannot_label_missing_results_as_zero():
    from wannado.drl.core.types import TrainResult
    from wannado.drl.reporter.paper_reporter import evaluate_drl_suite

    def train_custom(_env):
        return TrainResult("custom", 1, 1, 0.0, zero_policy, None, {})

    with pytest.raises(ValueError, match="evaluation"):
        evaluate_drl_suite(object(), [train_custom], seeds=[1], run_preflight=False)


def test_fractional_discrete_action_is_not_relabelled():
    with pytest.raises(ValueError, match="Discrete actions"):
        OfflineTransitionDataset.from_arrays([0, 1], [0.8, 0.2], [1, 1], [1, 2], [1, 1], is_discrete=True)


def test_singleton_fitted_categorical_behavior_is_a_distribution():
    ds = OfflineTransitionDataset.from_arrays([0], [0], [1], [1], [1], action_dim=3)
    fit = risk.fit_behavior_propensity(ds, num_steps=1)
    assert fit.pred_means_or_probs.sum() == pytest.approx(1.0)
    assert fit.behavior_probs[0] == pytest.approx(fit.pred_means_or_probs[0, 0])


def test_singleton_wis_keeps_point_without_certifying_uncertainty():
    result = risk.evaluate_offline_wis(dataset([3], [1], behavior_probs=[0.5]), zero_policy)
    assert result["wis_return"] == pytest.approx(3)
    assert np.isnan(result["wis_lcb_95"])
