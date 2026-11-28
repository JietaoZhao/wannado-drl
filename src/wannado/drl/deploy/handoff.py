"""Evidence-bound TorchScript handoff with parity on customer-supplied observations."""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile

import numpy as np
import torch

from wannado.drl.core.checkpoint import PolicyBundle, load_policy
from wannado.drl.core.obs_spec import format_obs_single
from wannado.drl.deploy.exporter import export_policy_deployment
from wannado.drl.reporter.acceptance import _FILES, verify_acceptance_report
from wannado.drl.reporter.dossier import _sha256_file, build_drl_dossier, verify_drl_dossier_integrity

_MODEL = "policy_fused.ts.pt"
_CARD = "handoff.json"
_DOSSIER = "drl_conformity_dossier.json"


def _read_review(review_dir: Path, private: Path, key: str) -> tuple[dict[str, Any], str]:
    if review_dir.is_symlink() or not review_dir.is_dir():
        raise ValueError("Expected an acceptance review directory.")
    entries = list(review_dir.iterdir())
    if {p.name for p in entries} != set(_FILES.values()) or any(p.is_symlink() or not p.is_file() for p in entries):
        raise ValueError("The acceptance packet contains missing, extra or nonregular files.")
    private.mkdir()
    for entry in entries:
        shutil.copyfile(entry, private / entry.name)
    check = verify_acceptance_report(private, signing_key=key, require_signature=True)
    if not check["valid"]:
        raise ValueError("Acceptance review verification failed: " + " ".join(check["errors"]))
    if not check["gate_passed"]:
        raise ValueError("The acceptance decision is blocked; a passing signed review is required.")
    dossier = json.loads((private / _DOSSIER).read_text(encoding="utf-8"))
    return dossier["verdict"], dossier["manifest_sha256"]


def _replay_inputs(
    path: Path,
    bundle: PolicyBundle,
    needs_mask: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    try:
        loaded = np.load(path, allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise TypeError("Replay must be an NPZ archive.")
        with loaded as data:
            if set(data.files) not in ({"observations"}, {"observations", "action_masks"}) or len(
                set(data.files)
            ) != len(data.files):
                raise ValueError("Replay NPZ requires observations and accepts an optional action_masks array.")
            obs = data["observations"]
            masks = data.get("action_masks", None)
    except (BadZipFile, EOFError) as exc:
        raise ValueError("Cannot read replay NPZ.") from exc
    spec = bundle.obs_spec
    if obs.ndim < 2 or len(obs) == 0:
        raise ValueError("Provide at least one batched replay observation.")
    dtype = np.uint8 if spec.dtype == "uint8" else np.float32
    if obs.dtype != dtype or not np.isfinite(obs).all():
        raise ValueError(f"Replay observations must contain finite {np.dtype(dtype)} values.")
    raw = obs
    if obs.shape[1:] != tuple(spec.shape):
        leaf = spec.leaves.get("obs")
        if spec.kind == "image" and leaf is not None and obs.shape[1:] == tuple(leaf.raw_shape):
            obs = np.stack([format_obs_single(x, spec) for x in raw])
        else:
            raise ValueError(f"Replay shape {obs.shape[1:]} differs from expected policy input {tuple(spec.shape)}.")
    if needs_mask and masks is None:
        raise ValueError("Acceptance observed action masks. Provide replay action_masks for each observation.")
    if masks is not None:
        meta = bundle.action_meta
        if not meta.get("is_discrete") and meta.get("action_nvec") is None:
            raise ValueError("Continuous policies do not accept action masks.")
        groups = meta.get("action_nvec") or [meta["action_dim"]]
        if masks.shape != (len(obs), sum(groups)) or masks.dtype.kind not in "bufi" or not np.isin(masks, [0, 1]).all():
            raise ValueError(
                "action_masks must be binary, with one column per discrete action and one row per observation."
            )
        masks = masks.astype(np.bool_)
        for group in np.split(masks, np.cumsum(groups)[:-1], axis=1):
            if not np.all(group.any(axis=1)):
                raise ValueError("Every discrete action group requires at least one valid action per observation.")
    return raw, np.ascontiguousarray(obs), masks


def _source_checks(verdict: dict[str, Any], require_stress: bool, *, new_export: bool = False) -> tuple[Any, str]:
    stress = verdict.get("stress")
    if (stress is not None or require_stress) and (
        not isinstance(stress, dict)
        or stress.get("passed") is not True
        or stress.get("scope") != "simulation_only"
        or stress.get("hardware_tested") is not False
        or stress.get("red_flags")
        or not stress.get("thresholds")
        or not stress.get("runs")
        or [row.get("seed") for row in stress["runs"]] != verdict["protocol"]["seeds"]
        or any(row.get("passed") is not True or not row.get("scenarios") for row in stress["runs"])
    ):
        raise ValueError("This handoff requires passing simulator stress evidence for every seed.")
    mode = verdict["protocol"].get("raw_action_validation")
    if mode is None:
        if new_export:
            raise ValueError(
                "This historical review lacks raw action validation. Run accept again with the original policy before export."
            )
        return stress, "not_recorded_in_source"
    if mode != "before_adapter_projection" or not all(row.get("raw_actions_valid") is True for row in verdict["runs"]):
        raise ValueError("Source raw action validation is incomplete.")
    return stress, mode


def export_accepted_policy(
    review_dir: str | Path,
    policy_path: str | Path,
    replay_path: str | Path,
    out_dir: str | Path,
    *,
    signing_key: str,
    max_abs_tol: float = 1e-5,
    require_stress: bool = False,
) -> dict[str, Any]:
    """Publish a signed shadow-inference handoff after checking the accepted model and replaying measured inputs."""
    if not signing_key or not math.isfinite(max_abs_tol) or max_abs_tol < 0:
        raise ValueError("Provide a nonempty signing key and a finite, nonnegative parity tolerance.")
    target = Path(out_dir).absolute()
    if os.path.lexists(target):
        raise FileExistsError(f"Handoff destination already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".policy-handoff-", dir=target.parent) as tmp:
        private = Path(tmp)
        verdict, manifest = _read_review(Path(review_dir), private / "review", signing_key)
        ident = verdict["policy"]
        if (
            ident.get("kind") != "checkpoint"
            or not str(ident.get("backend", "")).startswith("policy_bundle:")
            or ident.get("preprocessing_sha256")
            or ident.get("preprocessing") == "explicit_frozen_vector"
        ):
            raise ValueError(
                "Handoff requires an accepted single-agent PolicyBundle checkpoint with embedded preprocessing."
            )
        stress, action_validation = _source_checks(verdict, require_stress, new_export=True)
        checkpoint = private / "candidate.pt"
        shutil.copyfile(policy_path, checkpoint)
        checkpoint_sha = _sha256_file(checkpoint)
        if checkpoint_sha != ident["sha256"]:
            raise ValueError("Checkpoint SHA-256 differs from the accepted policy.")
        bundle = load_policy(checkpoint, device="cpu")
        if not isinstance(bundle, PolicyBundle) or bundle.obs_spec.kind not in ("vector", "image"):
            raise ValueError("Handoff supports feed-forward PolicyBundles with vector or image observations.")
        replay = private / "replay.npz"
        shutil.copyfile(replay_path, replay)
        saw_masks = verdict["preflight"]["summary"].get("saw_action_mask", False)
        raw, inputs, masks = _replay_inputs(replay, bundle, bool(saw_masks))
        work = private / "export"
        exported = export_policy_deployment(
            bundle,
            work,
            formats=("torchscript",),
            include_action_mask=masks is not None,
            max_abs_tol=max_abs_tol,
            device="cpu",
        )
        if not exported.passed:
            raise ValueError(
                f"Fused export failed native parity; maximum absolute difference {exported.max_abs_diff:g}."
            )
        module = torch.jit.load(str(work / _MODEL), map_location="cpu").eval()
        discrete = bool(bundle.action_meta.get("is_discrete") or bundle.action_meta.get("action_nvec"))
        max_diff = 0.0
        with torch.inference_mode():
            for offset in range(0, len(inputs), 256):
                end = min(offset + 256, len(inputs))
                batch = torch.from_numpy(inputs[offset:end])
                actions = module(batch) if masks is None else module(batch, torch.from_numpy(masks[offset:end]))
                actual = actions.cpu().numpy()
                expected = np.asarray(
                    [
                        bundle.predict(raw[i], {"action_mask": masks[i]} if masks is not None else {})
                        for i in range(offset, end)
                    ]
                )
                if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
                    raise ValueError("Replay produced a nonfinite action or mismatched action shapes.")
                diff = float(np.abs(actual.astype(np.float64) - expected.astype(np.float64)).max())
                if (discrete and diff != 0.0) or diff > max_abs_tol:
                    raise ValueError(
                        f"Replay parity failed in rows {offset}–{end - 1}; maximum absolute difference {diff:g}."
                    )
                max_diff = max(max_diff, diff)
        stage = private / "handoff"
        stage.mkdir()
        shutil.move(str(work / _MODEL), stage / _MODEL)
        card = {
            "schema_version": "wannado.drl.policy_handoff.v1",
            "passed": True,
            "scope": "offline_replay_shadow_inference",
            "source_manifest_sha256": manifest,
            "checkpoint_sha256": checkpoint_sha,
            "replay_sha256": _sha256_file(replay),
            "model_sha256": _sha256_file(stage / _MODEL),
            "model": _MODEL,
            "task": verdict["task"],
            "backend": ident["backend"],
            "observation_dtype": str(inputs.dtype),
            "observation_shape": list(inputs.shape[1:]),
            "replay_observation_shape": list(raw.shape[1:]),
            "action_masks": masks is not None,
            "sample_count": len(raw),
            "max_abs_diff": max_diff,
            "max_abs_tol": max_abs_tol,
            "preprocessing": "embedded_frozen" if bundle.obs_rms is not None else "identity",
            "action_comparison": "exact" if discrete else "absolute_tolerance",
            "source_raw_action_validation": action_validation,
            "simulator_stress": stress,
            "hardware_validated": False,
        }
        (stage / _CARD).write_text(
            json.dumps(card, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        build_drl_dossier(stage, verdict=card, signing_key=signing_key)
        stage.rename(target)
    return card


def verify_policy_handoff(
    out_dir: str | Path,
    *,
    signing_key: str,
    review_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify the sealed binary and parity record without executing policy code."""
    root = Path(out_dir)
    errors: list[str] = []
    card: dict[str, Any] = {}
    try:
        if not signing_key or root.is_symlink() or not root.is_dir():
            raise ValueError("Handoff verification requires a directory and a nonempty signing key.")
        names = {_MODEL, _CARD, _DOSSIER}
        entries = list(root.iterdir())
        if {p.name for p in entries} != names or any(p.is_symlink() or not p.is_file() for p in entries):
            raise ValueError("Handoff contains missing, extra or nonregular files.")
        dossier = json.loads((root / _DOSSIER).read_text(encoding="utf-8"))
        if set(dossier["artifact_sha256"]) != {_MODEL, _CARD}:
            raise ValueError("Handoff manifest inventory mismatch.")
        ok, issues = verify_drl_dossier_integrity(root / _DOSSIER, signing_key=signing_key)
        if not ok:
            raise ValueError(" ".join(issues))
        card = json.loads((root / _CARD).read_text(encoding="utf-8"))
        if (
            card != dossier["verdict"]
            or card["schema_version"] != "wannado.drl.policy_handoff.v1"
            or card["scope"] != "offline_replay_shadow_inference"
            or card["passed"] is not True
            or card["hardware_validated"] is not False
            or card["model"] != _MODEL
            or card["model_sha256"] != dossier["artifact_sha256"][_MODEL]
            or (card["action_comparison"] == "exact" and card["max_abs_diff"] != 0)
            or type(card["sample_count"]) is not int
            or card["sample_count"] <= 0
            or not math.isfinite(card["max_abs_tol"])
            or not 0 <= card["max_abs_diff"] <= card["max_abs_tol"]
        ):
            raise ValueError("Handoff decision, replay parity or exported binary identity is inconsistent.")
        if review_dir is not None:
            with TemporaryDirectory(prefix="wannado-drl-review-") as tmp:
                source, digest = _read_review(Path(review_dir), Path(tmp) / "review", signing_key)
            stress, mode = _source_checks(source, False)
            if (
                card["source_manifest_sha256"] != digest
                or card["checkpoint_sha256"] != source["policy"]["sha256"]
                or card["simulator_stress"] != stress
                or card["source_raw_action_validation"] != mode
            ):
                raise ValueError("Handoff references a different acceptance review or checkpoint.")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        errors.append(str(exc))
    return {
        "valid": not errors,
        "errors": errors,
        "source_review_verified": review_dir is not None and not errors,
        "sample_count": card.get("sample_count") if not errors else None,
    }
