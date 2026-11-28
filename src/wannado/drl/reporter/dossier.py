"""Cryptographically sealed DRL conformity dossiers, SARIF 2.1.0 audit logs, and PR baseline regression gates."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _digest_matches(recorded: Any, expected: str) -> bool:
    return isinstance(recorded, str) and recorded.isascii() and hmac.compare_digest(recorded, expected)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class DRLConformityDossier:
    """Tamper-evident artifact manifest & verification dossier for production DRL releases."""

    schema_version: str
    timestamp_utc: str
    package_version: str
    passed: bool
    verdict: dict[str, Any]
    artifact_sha256: dict[str, str]
    manifest_sha256: str
    hmac_sha256: str | None = None
    sim2real_summary: dict[str, Any] | None = None
    deployment_summary: dict[str, Any] | None = None
    baseline_comparison: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False) + "\n"


def _compute_manifest_payload(dossier_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": dossier_dict["schema_version"],
        "timestamp_utc": dossier_dict["timestamp_utc"],
        "package_version": dossier_dict["package_version"],
        "passed": dossier_dict["passed"],
        "verdict": dossier_dict["verdict"],
        "artifact_sha256": dossier_dict["artifact_sha256"],
        "sim2real_summary": dossier_dict.get("sim2real_summary"),
        "deployment_summary": dossier_dict.get("deployment_summary"),
        "baseline_comparison": dossier_dict.get("baseline_comparison"),
        # v1 emitted an empty extension map; keep those original signatures verifiable.
        **({"extra": dossier_dict["extra"]} if dossier_dict.get("extra") else {}),
    }


def build_drl_dossier(
    out_dir: str | Path,
    *,
    verdict: dict[str, Any],
    package_version: str = "1.3.0",
    sim2real_report: dict[str, Any] | None = None,
    deploy_report: dict[str, Any] | None = None,
    baseline_comparison: dict[str, Any] | None = None,
    signing_key: str | None = None,
    filename: str = "drl_conformity_dossier.json",
) -> tuple[DRLConformityDossier, Path]:
    """Hash all artifacts under ``out_dir``, sign manifest, and write ``drl_conformity_dossier.json``."""
    if not isinstance(verdict.get("passed"), bool):
        raise TypeError("A dossier requires an explicit boolean verdict.passed.")
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    dossier_path = root / filename

    artifact_digests: dict[str, str] = {}
    for item in sorted(root.rglob("*")):
        if item.is_file() and item.resolve() != dossier_path.resolve():
            if not item.resolve().is_relative_to(root):
                raise ValueError(f"Artifact outside the dossier directory: {item}")
            rel = item.relative_to(root).as_posix()
            artifact_digests[rel] = _sha256_file(item)

    raw_base: dict[str, Any] = {
        "schema_version": "wannado_drl_dossier_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "package_version": str(package_version),
        "passed": verdict["passed"],
        "verdict": dict(verdict),
        "artifact_sha256": artifact_digests,
        "sim2real_summary": sim2real_report,
        "deployment_summary": deploy_report,
        "baseline_comparison": baseline_comparison,
    }
    manifest_digest = hashlib.sha256(_canonical_json(_compute_manifest_payload(raw_base)).encode("utf-8")).hexdigest()

    key = signing_key if signing_key is not None else os.environ.get("WANNADO_DRL_SIGNING_KEY")
    sig: str | None = None
    if key:
        sig = hmac.new(key.encode("utf-8"), manifest_digest.encode("utf-8"), hashlib.sha256).hexdigest()

    dossier = DRLConformityDossier(
        schema_version=raw_base["schema_version"],
        timestamp_utc=raw_base["timestamp_utc"],
        package_version=raw_base["package_version"],
        passed=raw_base["passed"],
        verdict=raw_base["verdict"],
        artifact_sha256=artifact_digests,
        manifest_sha256=manifest_digest,
        hmac_sha256=sig,
        sim2real_summary=sim2real_report,
        deployment_summary=deploy_report,
        baseline_comparison=baseline_comparison,
    )
    dossier_path.write_text(dossier.to_json(), encoding="utf-8")
    return dossier, dossier_path


def verify_drl_dossier_integrity(
    dossier_path: str | Path,
    *,
    signing_key: str | None = None,
) -> tuple[bool, list[str]]:
    """Verify artifact SHA-256 digests, manifest hash, and optional HMAC-SHA256 signature."""
    d_path = Path(dossier_path).resolve()
    root = d_path.parent
    errors: list[str] = []

    try:
        data = json.loads(d_path.read_text(encoding="utf-8"))
        payload = _compute_manifest_payload(data)
        verdict = data["verdict"]
        if (not isinstance(verdict, dict) or not isinstance(data["passed"], bool)
                or verdict.get("passed") is not data["passed"]):
            raise ValueError("Signed dossier and verdict require the same boolean status.")
        if not isinstance(data["artifact_sha256"], dict) or not isinstance(data.get("extra", {}), dict):
            raise TypeError("Invalid manifest mappings.")
        expected_manifest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return False, [f"Invalid dossier: {exc}"]
    if not _digest_matches(data.get("manifest_sha256"), expected_manifest):
        errors.append("manifest_sha256 mismatch: dossier contents were modified after sealing.")

    for rel, expected_sha in (data.get("artifact_sha256") or {}).items():
        art_path = root / rel
        if not art_path.resolve().is_relative_to(root) or not art_path.is_file():
            errors.append(f"Missing dossier artifact '{rel}'.")
            continue
        try:
            actual_sha = _sha256_file(art_path)
        except OSError as exc:
            errors.append(f"Unreadable dossier artifact '{rel}': {exc}")
            continue
        if not _digest_matches(expected_sha, actual_sha):
            errors.append(f"SHA-256 tamper mismatch on artifact '{rel}'.")

    key = signing_key if signing_key is not None else os.environ.get("WANNADO_DRL_SIGNING_KEY")
    recorded_sig = data.get("hmac_sha256")
    if key is not None:
        if not recorded_sig:
            errors.append("Signing key supplied, but dossier contains no hmac_sha256 signature.")
        else:
            expected_sig = hmac.new(key.encode("utf-8"), expected_manifest.encode("utf-8"), hashlib.sha256).hexdigest()
            if not _digest_matches(recorded_sig, expected_sig):
                errors.append("HMAC-SHA256 signature verification failed.")

    return len(errors) == 0, errors


def compare_drl_verdicts(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_iqm_drop_ratio: float = 0.05,
    max_cost_increase: float = 0.05,
) -> dict[str, Any]:
    """Compare current verification verdict against a golden baseline verdict for CI PR regression gating."""
    regressions: list[str] = []
    per_algo: dict[str, Any] = {}

    if not all(math.isfinite(x) and x >= 0 for x in (max_iqm_drop_ratio, max_cost_increase)):
        raise ValueError("Regression tolerances must be finite and nonnegative.")

    def number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            return None
        return float(value) if math.isfinite(value) else None

    if not isinstance(baseline, dict) or not isinstance(current, dict):
        return {"regression_detected": True, "regressions": ["invalid_verdict"], "per_algo": {}}
    if not all(isinstance(v.get("passed"), bool) for v in (baseline, current)):
        regressions.append("missing_or_invalid_gate_status")
    elif baseline["passed"] and not current["passed"]:
        regressions.append(f"overall_gate_regressed(stage_failed={current.get('stage_failed')})")

    cur_algos = current.get("algorithms")
    base_algos = baseline.get("algorithms")
    if not isinstance(base_algos, dict) or not base_algos:
        regressions.append("empty_or_invalid_baseline_algorithms")
        base_algos = {}
    if not isinstance(cur_algos, dict):
        regressions.append("invalid_current_algorithms")
        cur_algos = {}
    for aid, b_info in base_algos.items():
        c_info = cur_algos.get(aid)
        if not isinstance(b_info, dict) or not isinstance(c_info, dict):
            regressions.append(f"missing_or_invalid_algorithm:{aid}")
            continue
        reasons: list[str] = []
        b_stats = b_info.get("seed_stats")
        c_stats = c_info.get("seed_stats")
        b_iqm = number(b_stats.get("iqm")) if isinstance(b_stats, dict) else None
        c_iqm = number(c_stats.get("iqm")) if isinstance(c_stats, dict) else None
        delta = None
        if b_iqm is None or c_iqm is None:
            reasons.append("missing_or_nonfinite_iqm")
        else:
            delta = c_iqm - b_iqm
            tolerance = max_iqm_drop_ratio * max(abs(b_iqm), 1.0)
            if -delta > tolerance:
                reasons.append(f"iqm_drop({b_iqm:.2f}->{c_iqm:.2f} > tol {tolerance:.2f})")
        if b_info.get("audit_passed") is True and c_info.get("audit_passed") is not True:
            reasons.append(f"audit_failed:{c_info.get('red_flags')}")
        if b_info.get("mean_episode_cost") is not None or c_info.get("mean_episode_cost") is not None:
            old_cost, new_cost = number(b_info.get("mean_episode_cost")), number(c_info.get("mean_episode_cost"))
            if new_cost is None or (b_info.get("mean_episode_cost") is not None and old_cost is None):
                reasons.append("missing_or_nonfinite_cost")
            elif old_cost is not None and new_cost - old_cost > max_cost_increase:
                reasons.append(f"cost_increase({old_cost:.3f}->{new_cost:.3f})")
        if reasons:
            regressions.append(f"{aid}: " + "; ".join(reasons))
        per_algo[aid] = {"baseline_iqm": b_iqm, "current_iqm": c_iqm,
                         "iqm_delta": round(delta, 4) if delta is not None else None,
                         "regressed": bool(reasons), "reasons": reasons}

    return {
        "regression_detected": len(regressions) > 0,
        "regressions": regressions,
        "per_algo": per_algo,
    }


def export_drl_sarif(verdict: dict[str, Any], out_path: str | Path) -> Path:
    """Export Stage 1 probes, Stage 3 rigor red flags, and regression findings to SARIF 2.1.0."""
    target = Path(out_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    def _add(rule_id: str, level: str, message: str) -> None:
        results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {"text": message},
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": "drl_lab/interface.py"}}}],
            }
        )

    for err in verdict.get("errors") or []:
        _add("WDRL-STAGE1-ERR", "error", str(err))
    for warn in verdict.get("warnings") or []:
        _add("WDRL-STAGE1-WARN", "warning", str(warn))
    for aid, info in (verdict.get("algorithms") or {}).items():
        for flag in info.get("red_flags") or []:
            _add(f"WDRL-AUDIT-{str(flag).upper()}", "error", f"[{aid}] Rigor audit flagged: {flag}")
    for flag in (verdict.get("sim2real") or {}).get("red_flags") or []:
        _add("WDRL-SIM2REAL", "error", str(flag))
    for reg in (verdict.get("baseline_comparison") or {}).get("regressions") or []:
        _add("WDRL-PR-REGRESSION", "error", str(reg))

    sarif_payload = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "wannado-drl verify",
                        "informationUri": "https://github.com/JietaoZhao/wannado-drl",
                    }
                },
                "properties": {"verdict_sha256": hashlib.sha256(_canonical_json(verdict).encode("utf-8")).hexdigest()},
                "results": results,
            }
        ],
    }
    target.write_text(json.dumps(sarif_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target
