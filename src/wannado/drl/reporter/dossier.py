"""Cryptographically sealed DRL conformity dossiers, SARIF 2.1.0 audit logs, and PR baseline regression gates."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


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
    }


def build_drl_dossier(
    out_dir: str | Path,
    *,
    verdict: dict[str, Any],
    package_version: str = "1.2.0",
    sim2real_report: dict[str, Any] | None = None,
    deploy_report: dict[str, Any] | None = None,
    baseline_comparison: dict[str, Any] | None = None,
    signing_key: str | None = None,
    filename: str = "drl_conformity_dossier.json",
) -> tuple[DRLConformityDossier, Path]:
    """Hash all artifacts under ``out_dir``, sign manifest, and write ``drl_conformity_dossier.json``."""
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    dossier_path = root / filename

    artifact_digests: dict[str, str] = {}
    for item in sorted(root.rglob("*")):
        if item.is_file() and item.resolve() != dossier_path.resolve():
            rel = item.relative_to(root).as_posix()
            artifact_digests[rel] = _sha256_file(item)

    raw_base: dict[str, Any] = {
        "schema_version": "wannado_drl_dossier_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "package_version": str(package_version),
        "passed": bool(verdict.get("passed", False)),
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

    data = json.loads(d_path.read_text(encoding="utf-8"))
    expected_manifest = hashlib.sha256(_canonical_json(_compute_manifest_payload(data)).encode("utf-8")).hexdigest()
    if not hmac.compare_digest(str(data.get("manifest_sha256", "")), expected_manifest):
        errors.append("manifest_sha256 mismatch: dossier contents were modified after sealing.")

    for rel, expected_sha in (data.get("artifact_sha256") or {}).items():
        art_path = root / rel
        if not art_path.exists():
            errors.append(f"Missing dossier artifact '{rel}'.")
            continue
        actual_sha = _sha256_file(art_path)
        if not hmac.compare_digest(actual_sha, str(expected_sha)):
            errors.append(f"SHA-256 tamper mismatch on artifact '{rel}'.")

    key = signing_key if signing_key is not None else os.environ.get("WANNADO_DRL_SIGNING_KEY")
    recorded_sig = data.get("hmac_sha256")
    if key is not None:
        if not recorded_sig:
            errors.append("Signing key supplied, but dossier contains no hmac_sha256 signature.")
        else:
            expected_sig = hmac.new(key.encode("utf-8"), expected_manifest.encode("utf-8"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(str(recorded_sig), expected_sig):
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

    if baseline.get("passed", False) and not current.get("passed", False):
        regressions.append(f"overall_gate_regressed(stage_failed={current.get('stage_failed')})")

    cur_algos = current.get("algorithms") or {}
    base_algos = baseline.get("algorithms") or {}
    for aid, b_info in base_algos.items():
        if aid not in cur_algos:
            regressions.append(f"missing_baseline_algorithm:{aid}")
            continue
        c_info = cur_algos[aid]
        c_iqm = float((c_info.get("seed_stats") or {}).get("iqm", 0.0))
        b_iqm = float((b_info.get("seed_stats") or {}).get("iqm", 0.0))
        iqm_drop = b_iqm - c_iqm
        iqm_tol = float(max_iqm_drop_ratio) * max(abs(b_iqm), 1.0)

        algo_reg = False
        reasons: list[str] = []
        if b_info.get("audit_passed", True) and not c_info.get("audit_passed", True):
            algo_reg = True
            reasons.append(f"audit_failed:{c_info.get('red_flags')}")
        if iqm_drop > iqm_tol:
            algo_reg = True
            reasons.append(f"iqm_drop({b_iqm:.2f}->{c_iqm:.2f} > tol {iqm_tol:.2f})")

        b_cost = b_info.get("mean_episode_cost")
        c_cost = c_info.get("mean_episode_cost")
        if b_cost is not None and c_cost is not None and float(c_cost) - float(b_cost) > float(max_cost_increase):
            algo_reg = True
            reasons.append(f"cost_increase({float(b_cost):.3f}->{float(c_cost):.3f})")

        if algo_reg:
            regressions.append(f"{aid}: " + "; ".join(reasons))
        per_algo[aid] = {
            "baseline_iqm": b_iqm,
            "current_iqm": c_iqm,
            "iqm_delta": round(c_iqm - b_iqm, 4),
            "regressed": algo_reg,
            "reasons": reasons,
        }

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
                "results": results,
            }
        ],
    }
    target.write_text(json.dumps(sarif_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target
