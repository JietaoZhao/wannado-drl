"""OPE likelihood and independent-evaluation evidence contracts."""
from types import SimpleNamespace

import numpy as np
import pytest

from wannado.drl.audit.rigor_auditor import audit_drl_rigor
from wannado.drl.core import offline_risk as risk
from wannado.drl.core.types import TrainResult
from wannado.drl.core.wrappers import OfflineTransitionDataset
from wannado.drl.reporter.paper_reporter import _extract_seed_eval_scores


def make_run(seed, **diagnostics):
    return TrainResult("cql", seed, 1, 0.0, lambda obs, info: 0, None, {}, train_diagnostics=diagnostics)


def test_repeated_seed_cannot_supply_independent_evidence():
    runs = [make_run(7, ope_wis_return=3)] * 3
    report = audit_drl_rigor(runs)
    assert not report.passed
    assert report.metrics["num_seeds"] == 1


def test_only_evaluated_seeds_count():
    runs = [make_run(1, ope_wis_return=2), make_run(2), make_run(3)]
    assert not audit_drl_rigor(runs).checks["multi_seed_count_ok"]


def test_nonfinite_ope_produces_failed_report():
    report = audit_drl_rigor([make_run(i, ope_fqe_value=np.nan) for i in range(3)])
    assert not report.passed
    assert "nonfinite_evaluation_metric" in report.red_flags


def test_missing_and_inconsistent_ope_scores_not_substituted():
    summary = SimpleNamespace(seed_runs=[{"seed": 0, "train_diagnostics": {"ope_fqe_value": 2, "ope_wdr_return": 5}}], seed_stats={})
    assert _extract_seed_eval_scores(summary) == [5]
    summary.seed_runs = []
    assert _extract_seed_eval_scores(summary) == []


def test_smoothed_discrete_target_conditions_on_mask():
    ds = OfflineTransitionDataset.from_arrays(
        [0, 1], [0, 2], [0, 1], [1, 2], [1, 1], action_dim=3,
        action_masks=[[1, 0, 0], [1, 0, 1]], behavior_probs=[1, 0.5],
    )
    # Valid target mass is 1 on the forced action, and epsilon on the only alternative.
    result = risk.evaluate_offline_wis(ds, lambda obs, info: 0, soft_eps=0.2)
    assert result["wis_return"] == pytest.approx(0.4 / 1.4)


def test_gaussian_joint_density_can_exceed_one():
    actions = np.zeros((2, 2), dtype=np.float32)
    scale = 0.1
    joint_at_mean = 1.0 / (2 * np.pi * scale ** 2)
    ds = OfflineTransitionDataset.from_arrays(
        [0, 1], actions, [0, 1], [1, 2], [1, 1], is_discrete=False,
        behavior_probs=[joint_at_mean, joint_at_mean / 2],
    )
    result = risk.evaluate_offline_wis(ds, lambda obs, info: np.zeros(2))
    assert result["wis_return"] == pytest.approx(2 / 3)


def test_invalid_logged_propensity_rejected():
    ds = OfflineTransitionDataset.from_arrays([0], [0], [1], [1], [1], behavior_probs=[0.0])
    with pytest.raises(ValueError, match="behavior"):
        risk.evaluate_offline_wis(ds, lambda obs, info: 0)


def test_extreme_gaussian_tail_ratios_stay_in_log_space():
    ds = OfflineTransitionDataset.from_arrays(
        [0, 1], np.zeros((2, 1)), [0, 1], [1, 2], [1, 1], is_discrete=False, behavior_probs=[1.0, 1.0],
    )
    result = risk.evaluate_offline_wis(ds, lambda obs, info: np.array([4.0 + float(obs[0]) / 100]))
    log_ratio = -0.5 * ((float(np.float32(4.01)) / 0.1) ** 2 - (4 / 0.1) ** 2)
    assert result["wis_return"] == pytest.approx(1 / (1 + np.exp(-log_ratio)), rel=2e-5)


def test_empty_dataset_cannot_produce_primary_ope_certification():
    ds = OfflineTransitionDataset.from_arrays([], np.array([], dtype=int), [], [], [], action_dim=2)
    with pytest.raises(ValueError, match="at least one"):
        risk.evaluate_offline_ope(ds, lambda obs, info: 0)
