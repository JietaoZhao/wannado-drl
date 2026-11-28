import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from wannado.drl.audit.policy_acceptance import run_policy_acceptance
from wannado.drl.core.checkpoint import PolicyBundle
from wannado.drl.core.networks import QNetwork
from wannado.drl.core.obs_spec import vector_obs_spec
from wannado.drl.core.wrappers import DictRunningMeanStd
from wannado.drl.deploy.handoff import _replay_inputs, export_accepted_policy, verify_policy_handoff
from wannado.drl.reporter.acceptance import write_acceptance_report
from wannado.drl.workspace import inventory_example


def _bundle():
    spec = vector_obs_spec(2)
    rms = DictRunningMeanStd(spec, clip=100.0)
    model = QNetwork(spec, 6, hidden_dims=())
    # Nearest four-unit order to booked demand plus three units of walk-in stock.
    orders = torch.arange(6, dtype=torch.float32) * 4
    with torch.no_grad():
        model.net[-1].weight.copy_(torch.stack((-2 * orders, 2 * orders), dim=1))
        model.net[-1].bias.copy_(6 * orders - orders.square())
    return PolicyBundle(
        algo_id="dqn",
        policy_kind="q_network",
        model=model,
        obs_spec=spec,
        obs_rms=rms,
        action_meta={"action_dim": 6, "is_discrete": True},
        policy_spec={"net_class": "QNetwork", "init_kwargs": {"action_dim": 6, "hidden_dims": ()}},
    )


@pytest.fixture(scope="module")
def accepted(tmp_path_factory):
    root = tmp_path_factory.mktemp("policy-acceptance")
    bundle = _bundle()
    policy = bundle.save(root / "inventory.pt")
    verdict = run_policy_acceptance(Path(inventory_example.__file__), policy_path=policy, seeds=(0, 1, 2), episodes=5)
    assert verdict["passed"], verdict["red_flags"]
    assert verdict["protocol"]["raw_action_validation"] == "before_adapter_projection"
    review = root / "review"
    write_acceptance_report(verdict, review, signing_key="team")
    measurements = []
    env = inventory_example.make_env()
    obs, _ = env.reset(seed=700)
    for _ in range(14):
        measurements.append(obs)
        obs, _, _, _, _ = env.step(bundle.predict(obs))
    env.close()
    replay = root / "replay.npz"
    np.savez(replay, observations=np.stack(measurements))
    return review, policy, replay


def test_export_matches_accepted_weights_measured_replay_and_signed_provenance(accepted, tmp_path):
    review, policy, replay = accepted
    target = tmp_path / "handoff"
    card = export_accepted_policy(review, policy, replay, target, signing_key="team")
    assert card["sample_count"] == 14 and card["max_abs_diff"] == 0
    assert card["preprocessing"] == "embedded_frozen" and card["hardware_validated"] is False
    moved = target.rename(tmp_path / "client-machine")
    check = verify_policy_handoff(moved, signing_key="team", review_dir=review)
    assert check["valid"] and check["source_review_verified"]
    assert not verify_policy_handoff(moved, signing_key="wrong")["valid"]
    observations = np.load(replay)["observations"]
    with torch.inference_mode():
        ts_actions = torch.jit.load(str(moved / card["model"]))(torch.from_numpy(observations)).numpy()
    np.testing.assert_array_equal(ts_actions, [_bundle().predict(x) for x in observations])
    with pytest.raises(FileExistsError):
        export_accepted_policy(review, policy, replay, moved, signing_key="team")
    (moved / card["model"]).write_bytes(b"changed")
    assert not verify_policy_handoff(moved, signing_key="team")["valid"]


@pytest.mark.parametrize(
    "fault", ["asset", "signature", "blocked", "missing_stress", "external_normalizer", "missing_mask"]
)
def test_rejected_eligibility_never_publishes_a_model(accepted, tmp_path, fault):
    review, policy, replay = accepted
    if fault == "asset":
        policy = tmp_path / "other.pt"
        shutil.copyfile(accepted[1], policy)
        with policy.open("ab") as fp:
            fp.write(b"changed")
    if fault in {"blocked", "external_normalizer", "missing_mask"}:
        verdict = json.loads((review / "acceptance.json").read_text())
        if fault == "blocked":
            verdict.update(passed=False, stage="policy_evaluation", red_flags=["failed control"])
        elif fault == "external_normalizer":
            verdict["policy"]["preprocessing_sha256"] = "f" * 64
        else:
            verdict["preflight"]["summary"]["saw_action_mask"] = True
        review = tmp_path / "review"
        write_acceptance_report(verdict, review, signing_key="team")
    target = tmp_path / "blocked"
    with pytest.raises(ValueError):
        export_accepted_policy(
            review,
            policy,
            replay,
            target,
            signing_key="wrong" if fault == "signature" else "team",
            require_stress=fault == "missing_stress",
        )
    assert not target.exists()


@pytest.mark.parametrize(
    "fault", ["empty", "numeric_dtype", "shape", "nan", "object", "fractional_mask", "deadlock", "mask_width"]
)
def test_invalid_replay_is_rejected_without_an_export(accepted, tmp_path, fault):
    review, policy, _ = accepted
    x = np.zeros((2, 2), dtype=np.float32)
    samples = {"observations": x}
    if fault == "empty":
        samples["observations"] = x[:0]
    elif fault == "numeric_dtype":
        samples["observations"] = x.astype(np.int64)
    elif fault == "shape":
        samples["observations"] = x.reshape(1, 4)
    elif fault == "nan":
        x[0, 0] = np.nan
    elif fault == "object":
        samples["observations"] = x.astype(object)
    else:
        mask = np.ones((2, 6), dtype=np.float32)
        if fault == "fractional_mask":
            mask[0, 0] = 0.5
        elif fault == "deadlock":
            mask[1] = 0.0
        elif fault == "mask_width":
            mask = mask[:, :3]
        samples["action_masks"] = mask
    path = tmp_path / "samples.npz"
    np.savez(path, **samples)
    with pytest.raises(ValueError):
        export_accepted_policy(review, policy, path, tmp_path / "export", signing_key="team")
    assert not (tmp_path / "export").exists()


def test_multidiscrete_mask_requires_a_valid_action_per_head(tmp_path):
    bundle = _bundle()
    bundle.action_meta.update(is_discrete=False, action_nvec=[2, 4])
    path = tmp_path / "masks.npz"
    np.savez(path, observations=np.zeros((1, 2), np.float32), action_masks=np.array([[0, 0, 1, 1, 1, 1]]))
    with pytest.raises(ValueError, match="group"):
        _replay_inputs(path, bundle, True)


def test_old_normalization_state_uses_default_and_new_checkpoint_preserves_clip(tmp_path):
    from wannado.drl.core.checkpoint import load_policy

    policy = _bundle()
    assert policy.obs_rms is not None
    old = policy.obs_rms.state_dict()
    old.pop("clip")
    legacy = DictRunningMeanStd(policy.obs_spec)
    legacy.load_state_dict(old)
    assert legacy.clip == 10.0
    checkpoint = policy.save(tmp_path / "frozen.pt")
    restored = load_policy(checkpoint, device="cpu")
    assert isinstance(restored, PolicyBundle) and restored.obs_rms is not None and restored.obs_rms.clip == 100.0
    raw = np.array([4.0, 18.0], np.float32)
    assert restored.predict(raw) == policy.predict(raw) == 4


def test_replay_mask_changes_exported_action_and_remains_verifiable(accepted, tmp_path):
    review, policy, replay = accepted
    with np.load(replay) as inputs:
        obs = inputs["observations"]
    masks = np.zeros((len(obs), 6), bool)
    masks[:, 0] = True
    replay = tmp_path / "masks.npz"
    np.savez(replay, observations=obs, action_masks=masks)
    target = tmp_path / "masked"
    card = export_accepted_policy(review, policy, replay, target, signing_key="team", max_abs_tol=10.0)
    model = torch.jit.load(str(target / card["model"]))
    with torch.inference_mode():
        np.testing.assert_array_equal(
            model(torch.from_numpy(obs), torch.from_numpy(masks)).numpy(), np.zeros(len(obs), dtype=int)
        )
    assert card["action_comparison"] == "exact" and card["max_abs_diff"] == 0
    assert verify_policy_handoff(target, signing_key="team", review_dir=review)["valid"]


def test_signed_legacy_review_is_readable_but_cannot_authorize_a_new_export(accepted, tmp_path):
    from wannado.drl.reporter.acceptance import verify_acceptance_report

    source, policy, replay = accepted
    verdict = json.loads((source / "acceptance.json").read_text())
    verdict["protocol"].pop("raw_action_validation")
    for row in verdict["runs"]:
        row.pop("raw_actions_valid")
    legacy = tmp_path / "legacy"
    write_acceptance_report(verdict, legacy, signing_key="team")
    assert verify_acceptance_report(legacy, signing_key="team")["gate_passed"] is True
    with pytest.raises(ValueError, match="Run accept again"):
        export_accepted_policy(legacy, policy, replay, tmp_path / "handoff", signing_key="team")
    assert not (tmp_path / "handoff").exists()
