import hashlib
import json

import numpy as np
import pytest
import torch

from wannado.drl.audit.probes import _spearman_corr
from wannado.drl.reporter.dossier import (
    build_drl_dossier,
    compare_drl_verdicts,
    export_drl_sarif,
    verify_drl_dossier_integrity,
)
from wannado.drl.safety.shield import (
    CBFActionFilter,
    CostCriticSafetyFilter,
    LinearConstraintSpec,
    RuntimeSafetyShield,
    project_box_and_polytope,
)


def test_projection_minimizes_distance_from_requested_action():
    x, ok = project_box_and_polytope([2, 0], low=[-1], high=[1], A=[[1, 1]], b=[0])
    assert ok
    np.testing.assert_allclose(x, [1, -1], atol=1e-6)


@pytest.mark.parametrize("kwargs", [{"low": [2], "high": [1]}, {"A": [[0]], "b": [-1]}])
def test_empty_feasible_set_is_reported(kwargs):
    assert not project_box_and_polytope([0], **kwargs)[1]


@pytest.mark.parametrize("kind", ["cost", "barrier"])
def test_nonfinite_safety_signal_cannot_certify_an_action(kind):
    filt = (CostCriticSafetyFilter(lambda s, a: a.sum() * torch.nan) if kind == "cost"
            else CBFActionFilter(lambda s: float("nan"), lambda s, a: s))
    _, violation, ok = filt.project([0], np.array([0.0]))
    assert not ok and violation > 0


def test_cost_projection_works_under_inference_mode():
    filt = CostCriticSafetyFilter(lambda s, a: a.sum())
    with torch.inference_mode():
        x, violation, ok = filt.project([0], np.array([1.0]))
    assert ok and x[0] <= 1e-6 and violation <= 1e-6


def test_shield_rechecks_linear_constraints_after_barrier():
    # x <= 0 and x >= 1 cannot simultaneously hold.
    shield = RuntimeSafetyShield(lambda s, i: np.array([0.0]),
                                 linear_constraints=LinearConstraintSpec(A=[[1]], b=[0]),
                                 cbf_filter=CBFActionFilter(lambda s: float(s[0]), lambda s, a: a, alpha_cbf=0))
    with pytest.raises(RuntimeError):
        shield([1.0])
    assert shield.telemetry()["max_post_constraint_violation"] > 0


def test_midrank_correlation_is_invariant_to_order_within_ties():
    x = np.repeat([0., 1.], 6)
    y = np.tile(np.arange(6), 2)
    assert _spearman_corr(x, y) == pytest.approx(0., abs=1e-12)
    assert _spearman_corr(x, np.ones_like(x)) == 0


def verdict():
    return {"passed": True, "algorithms": {"ppo": {"audit_passed": True, "seed_stats": {"iqm": -2.},
                                                    "mean_episode_cost": 1.}}}


@pytest.mark.parametrize("case", ["empty", "missing_iqm", "nan_iqm", "missing_cost", "inf_cost"])
def test_unusable_baseline_evidence_fails_gate(case):
    baseline, current = verdict(), verdict()
    algo = current["algorithms"]["ppo"]
    if case == "empty":
        baseline = {}
    elif case == "missing_iqm":
        algo["seed_stats"].clear()
    elif case == "nan_iqm":
        algo["seed_stats"]["iqm"] = float("nan")
    elif case == "missing_cost":
        del algo["mean_episode_cost"]
    else:
        algo["mean_episode_cost"] = float("-inf")
    assert compare_drl_verdicts(current, baseline)["regression_detected"]


def test_sarif_and_signed_dossier_bind_same_verdict(tmp_path):
    v = verdict()
    sarif = export_drl_sarif(v, tmp_path / "audit.sarif")
    dossier, path = build_drl_dossier(tmp_path, verdict=v, signing_key="fixture")
    expected = hashlib.sha256(json.dumps(dossier.verdict, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=False).encode()).hexdigest()
    assert json.loads(sarif.read_text())["runs"][0]["properties"]["verdict_sha256"] == expected
    data = json.loads(path.read_text())
    data["extra"] = {"new": 1}
    path.write_text(json.dumps(data))
    assert not verify_drl_dossier_integrity(path, signing_key="fixture")[0]


def test_sim2real_requires_an_external_policy_before_verification(tmp_path):
    from wannado.drl.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["verify", "--sim2real", "--interface", str(tmp_path/"interface.py")])
    assert exc.value.code == 2


def test_sarif_records_envelope_failure(tmp_path):
    v = {"passed": False, "algorithms": {"external_policy": {"red_flags": []}},
         "sim2real": {"passed": False, "red_flags": ["sim2real_safety_cost_breach"]}}
    results = json.loads(export_drl_sarif(v, tmp_path/"audit.json").read_text())["runs"][0]["results"]
    assert any("sim2real_safety_cost_breach" in item["message"]["text"] for item in results)


def test_final_safety_decision_is_invariant_to_constraint_units():
    shield = RuntimeSafetyShield(
        lambda s, i: np.array([0.0]),
        linear_constraints=LinearConstraintSpec(A=[[1.e-9]], b=[0.0]),
        cbf_filter=CBFActionFilter(lambda s: float(s[0]), lambda s, a: a, alpha_cbf=0),
    )
    with pytest.raises(RuntimeError):
        shield([1.0])
    assert shield.telemetry()["max_post_constraint_violation"] > 0.9


@pytest.mark.parametrize("field", ["manifest_sha256", "hmac_sha256"])
def test_malformed_digest_returns_verifier_diagnostics(tmp_path, field):
    _, path = build_drl_dossier(tmp_path, verdict=verdict(), signing_key="fixture")
    data = json.loads(path.read_text())
    data[field] = "无效"
    path.write_text(json.dumps(data))
    ok, errors = verify_drl_dossier_integrity(path, signing_key="fixture")
    assert not ok and errors


@pytest.mark.parametrize("bad_status", ["false", 0, None])
def test_dossier_requires_boolean_status(tmp_path, bad_status):
    with pytest.raises(TypeError, match="boolean"):
        build_drl_dossier(tmp_path, verdict={"passed": bad_status}, signing_key="fixture")
    assert not (tmp_path / "drl_conformity_dossier.json").exists()
