"""Offline review packet for a frozen policy evaluated against matched controls."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
from html import escape
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Any

from wannado.drl.reporter.dossier import _canonical_json, _compute_manifest_payload, _digest_matches, build_drl_dossier

_FILES = {
    "html": "review.html",
    "json": "acceptance.json",
    "sarif": "findings.sarif",
    "dossier": "drl_conformity_dossier.json",
}


def _text(value: Any) -> str:
    return escape(str(value), quote=True)


def _measurement(value: Any) -> str:
    if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
        return format(value, ".6g")
    return "Not measured"


def _findings(verdict: dict[str, Any]) -> list[tuple[str, str, str]]:
    findings: list[tuple[str, str, str]] = []
    by_seed: set[str] = set()
    for i, row in enumerate(verdict["runs"]):
        for flag in row["red_flags"]:
            findings.append((str(flag), f"Seed {row['seed']}", f"runs[{i}].red_flags"))
            by_seed.add(str(flag))
    for flag in verdict["red_flags"]:
        if str(flag) not in by_seed:
            findings.append((str(flag), str(verdict["stage"]), "red_flags"))
    if not verdict["passed"] and not findings:
        findings.append(("gate_failed", str(verdict["stage"]), "passed"))
    return findings


_LAYOUT = '<meta name="wannado-review-layout" content="2">'


def _stress_evidence(verdict: dict[str, Any]) -> str:
    if "stress_requested" not in verdict["protocol"]:
        return ""
    stress = verdict.get("stress")
    if not isinstance(stress, dict):
        return "<section><h2>Simulator stress</h2><p>No stress scenarios were executed.</p></section>"
    thresholds = stress["thresholds"]
    cost = thresholds.get("max_episode_cost")
    limit = _measurement(cost) if cost is not None else "No cost gate requested"
    cells = []
    for run in stress["runs"]:
        for scenario in run["scenarios"]:
            cells.append(f"<tr><th scope='row'>{_text(scenario['name'])}</th>"
                         f"<td>{_text(run['seed'])}</td><td>{_measurement(scenario.get('retention_ratio'))}</td>"
                         f"<td>{_measurement(scenario.get('max_episode_cost'))}</td>"
                         f"<td>{_measurement(scenario.get('cost_steps'))} / {_measurement(scenario.get('observed_steps'))}</td></tr>")
    rows = "".join(cells) or "<tr><td colspan='5'>No completed scenario measurements.</td></tr>"
    return (f"<section><h2>Simulator stress · {'Passed' if stress['passed'] else 'Blocked'}</h2>"
            f"<p>Required return retention: {_measurement(thresholds.get('min_retention_ratio'))} · "
            f"Maximum cost per episode: {_text(limit)}</p><div class='scroll'><table><thead><tr>"
            f"<th>Scenario</th><th>Seed</th><th>Return retention</th><th>Peak episode cost</th>"
            f"<th>Steps reporting cost / observed</th></tr></thead><tbody>{rows}</tbody></table></div></section>")


def _domain_evidence(verdict: dict[str, Any]) -> str:
    rows = verdict["runs"]
    metric_names = sorted({name for row in rows for name in (row.get("task_metrics") or {})})
    protocol = verdict["protocol"]
    identity = verdict["policy"]
    cells = []
    for name in metric_names:
        values = "".join(f"<td>{_measurement(row.get('task_metrics', {}).get(name))}</td>" for row in rows)
        cells.append(f"<tr><th scope='row'>{_text(name)}</th>{values}</tr>")
    if cells:
        headers = "".join(f"<th>Seed {_text(row['seed'])}</th>" for row in rows)
        measurements = (f'<div class="scroll"><table><caption>Mean simulator-reported metrics per evaluation seed</caption>'
                        f'<thead><tr><th>Task metric</th>{headers}</tr></thead><tbody>{"".join(cells)}</tbody></table></div>')
    else:
        measurements = "<p>No task metrics were reported.</p>"
    return (f"<section><h2>Task outcomes</h2>{measurements}</section>"
            f"<section><h2>Evaluation settings</h2>"
            f"<p>Reward unit: <strong>{_text(protocol.get('reward_unit') or 'Not recorded')}</strong> · "
            f"Episode step limit: {_text(protocol.get('max_episode_steps') or 'Not recorded')}</p>"
            f"<p>Policy preprocessing: <code>{_text(identity.get('preprocessing') or 'Not recorded')}</code><br>"
            f"Preprocessing SHA-256: <code>{_text(identity.get('preprocessing_sha256') or 'No file digest recorded')}</code><br>"
            f"Environment SHA-256: <code>{_text(protocol.get('environment_sha256') or 'Not recorded')}</code></p></section>")


def _render_html(verdict: dict[str, Any], findings: list[tuple[str, str, str]], *, enhanced: bool = True) -> str:
    rows = verdict["runs"]
    protocol = verdict["protocol"]
    state = "Passed" if verdict["passed"] else "Blocked"
    tone = "pass" if verdict["passed"] else "fail"
    identity = verdict["policy"]
    summary = verdict["summary"]
    observations = []
    for row in rows:
        observations.append(
            f"<tr><th scope='row'>{_text(row['seed'])}</th><td>{_measurement(row['policy_mean_return'])}</td>"
            f"<td>{_measurement(row['random_mean_return'])}</td><td>{_measurement(row.get('heuristic_mean_return'))}</td>"
            f"<td>{_measurement(row.get('mean_cost'))}</td><td>{'Passed' if row['passed'] else 'Blocked'}</td></tr>"
        )
    seed_body = "".join(observations) or "<tr><td colspan='6'>Evaluation did not produce a seed result.</td></tr>"
    findings_html = ""
    if findings:
        items = "".join(f"<li><strong>{_text(where)}</strong> · <code>{_text(flag)}</code></li>"
                        for flag, where, _ in findings)
        findings_html = f"<section><h2>Findings</h2><ul>{items}</ul></section>"
    actions = verdict.get("recommendations") or []
    if actions:
        findings_html += "<section><h2>Recommended actions</h2><ul>" + "".join(
            f"<li>{_text(action)}</li>" for action in actions
        ) + "</ul></section>"
    source_rows = []
    for name, resource in (("Policy", identity), ("Interface", verdict.get("interface") or {})):
        digest = resource.get("sha256") or "No file digest recorded"
        source_rows.append(f"<tr><th scope='row'>{name}</th><td>{_text(resource.get('source', 'Not recorded'))}</td>"
                           f"<td><code>{_text(digest)}</code></td></tr>")
    layout = _LAYOUT if enhanced else ""
    font = "Inter,system-ui,sans-serif" if enhanced else "system-ui,sans-serif"
    outcomes = _domain_evidence(verdict) + _stress_evidence(verdict) if enhanced else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_text(verdict['task'])} · Policy acceptance</title>
{layout}<style>
*{{box-sizing:border-box}}body{{font:16px/1.55 {font};color:#172c36;background:#f2f5f4;margin:0}}
main{{max-width:940px;background:white;margin:2rem auto;padding:clamp(1.25rem,5vw,4rem)}}
h1,h2,p{{margin:0 0 .7rem}}h1{{font-size:clamp(1.8rem,4vw,2.6rem);line-height:1.15}}
h2{{font-size:1.25rem}}section,footer{{margin-top:2rem}}header{{border-top:5px solid #17564b;padding-top:1.2rem}}
.result{{display:inline-block;font-weight:700;padding:.2em .65em;margin-left:.35em;border-radius:.2em}}
.pass{{background:#d4ece3;color:#125137}}.fail{{background:#fae0d5;color:#812f1d}}
dl{{display:flex;gap:2rem;flex-wrap:wrap;margin:1.25rem 0}}dd{{font:600 1.5rem system-ui;margin:0}}
dt,caption{{color:#46616b}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{text-align:left;border-bottom:1px solid #ccd7d7;padding:.55rem .45rem;vertical-align:top}}
caption{{text-align:left;padding-bottom:.5rem}}.scroll{{overflow-x:auto}}code{{overflow-wrap:anywhere}}
a{{color:#075568}}footer a{{display:inline-block;margin-right:1.2em}}@media print{{body,main{{background:white;margin:0}}section{{break-inside:avoid}}}}
</style></head><body><main>
<header><h1>{_text(verdict['task'])}</h1><p>Fixed-policy evaluation <span class="result {tone}">{state}</span></p>
<p>Backend <code>{_text(identity.get('backend') or 'Not recorded')}</code> · Decision stage <strong>{_text(verdict['stage'])}</strong></p></header>
<dl><div><dt>Completed seeds</dt><dd>{len(rows)}</dd></div>
<div><dt>Policy episodes</dt><dd>{_measurement(summary.get('episodes_evaluated'))}</dd></div>
<div><dt>Return IQM</dt><dd>{_measurement((summary.get('seed_stats') or {}).get('iqm'))}</dd></div></dl>
<section><h2>Matched controls</h2><div class="scroll"><table><caption>Mean episode returns by evaluation seed. Requested episodes per seed: {_text(protocol['episodes_per_seed'])}.</caption>
<thead><tr><th>Seed</th><th>Policy</th><th>Random</th><th>Heuristic</th><th>Mean cost</th><th>Gate</th></tr></thead>
<tbody>{seed_body}</tbody></table></div></section>{findings_html}{outcomes}
<section><h2>Evidence scope</h2><p>These runs evaluate one frozen policy across environment seeds.
Independent training runs, sensitivity to deployment shifts and hardware operation require separate evidence.</p>
<div class="scroll"><table><caption>Inputs recorded by the evaluator</caption><thead><tr><th>Input</th><th>Source</th><th>SHA-256</th></tr></thead>
<tbody>{''.join(source_rows)}</tbody></table></div></section>
<footer><a href="acceptance.json">Evaluation JSON</a><a href="findings.sarif">CI findings (SARIF)</a>
<a href="drl_conformity_dossier.json">Integrity manifest</a></footer></main></body></html>"""


def _sarif(payload: str, findings: list[tuple[str, str, str]]) -> dict[str, Any]:
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {"name": "wannado-drl policy acceptance"}},
            "properties": {"evidence_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest()},
            "results": [
                {"ruleId": flag, "level": "error", "message": {"text": f"{where}: {flag}"},
                 "locations": [{"physicalLocation": {"artifactLocation": {"uri": _FILES["json"]}},
                                "logicalLocations": [{"fullyQualifiedName": path}]}]}
                for flag, where, path in findings
            ],
        }],
    }


def _validate(verdict: dict[str, Any]) -> None:
    if verdict.get("schema_version") != "wannado.drl.policy_acceptance.v1" or not isinstance(verdict.get("passed"), bool):
        raise ValueError("Expected a v1 policy acceptance report with a boolean passed field.")
    rows = verdict["runs"]
    if not isinstance(rows, list) or any(not isinstance(row.get("passed"), bool) for row in rows):
        raise ValueError("Each seed result needs a boolean passed field.")
    if verdict["passed"]:
        recorded = [row["seed"] for row in rows]
        if (not recorded or len(set(recorded)) != len(recorded) or recorded != list(verdict["protocol"]["seeds"])
                or verdict["red_flags"] or any(not row["passed"] or row["red_flags"] for row in rows)):
            raise ValueError("A passing verdict requires a successful result for every requested seed.")


def write_acceptance_report(
    verdict: dict[str, Any], out_dir: str | Path, *, signing_key: str | None = None,
) -> dict[str, Path]:
    """Publish an immutable review directory with a human decision, machine evidence and artifact manifest."""
    _validate(verdict)
    payload = json.dumps(verdict, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    root = Path(out_dir).absolute()
    root.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(root):
        raise FileExistsError(f"Evidence destination already exists: {root}. Choose a new directory for this run.")
    findings = _findings(verdict)
    sarif = _sarif(payload, findings)
    with TemporaryDirectory(dir=root.parent, prefix=".acceptance-") as temp:
        stage = Path(temp) / "packet"
        stage.mkdir()
        (stage / _FILES["json"]).write_bytes(payload.encode("utf-8"))
        (stage / _FILES["html"]).write_text(_render_html(verdict, findings), encoding="utf-8")
        (stage / _FILES["sarif"]).write_text(json.dumps(sarif, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        build_drl_dossier(stage, verdict=verdict, signing_key=signing_key)
        stage.rename(root)
    return {role: root / name for role, name in _FILES.items()}


def _json_object(raw: bytes) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("JSON contains duplicate fields.")
        return result

    def bad_number(token: str) -> Any:
        raise ValueError(f"Nonfinite JSON number: {token}")

    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=bad_number)
    if not isinstance(obj, dict):
        raise TypeError("Expected a JSON object.")
    return obj


def _inspect_packet(
    out_dir: str | Path, signing_key: str | None, require_signature: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = Path(out_dir)
    errors: list[str] = []
    verdict: dict[str, Any] = {}
    signature = "unavailable"
    key = signing_key if signing_key is not None else os.environ.get("WANNADO_DRL_SIGNING_KEY")
    try:
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Expected a review packet directory.")
        files = set(_FILES.values())
        entries = {p.name: p for p in root.iterdir()}
        if set(entries) != files:
            raise ValueError(f"Packet inventory mismatch. Missing {sorted(files - entries.keys())}. Unexpected {sorted(entries.keys() - files)}.")
        for path in entries.values():
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular packet file: {path.name}.")
        content = {k: entries[name].read_bytes() for k, name in _FILES.items()}
        dossier = _json_object(content["dossier"])
        manifest = dossier["artifact_sha256"]
        if set(manifest) != files - {_FILES["dossier"]}:
            raise ValueError("Manifest must name exactly the three portable review artifacts.")
        for role in ("json", "sarif", "html"):
            name = _FILES[role]
            if not _digest_matches(manifest[name], hashlib.sha256(content[role]).hexdigest()):
                raise ValueError(f"Artifact SHA-256 mismatch: {name}.")
        digest = hashlib.sha256(_canonical_json(_compute_manifest_payload(dossier)).encode("utf-8")).hexdigest()
        if not _digest_matches(dossier["manifest_sha256"], digest):
            raise ValueError("Manifest SHA-256 mismatch.")
        recorded = dossier.get("hmac_sha256")
        signature = "unsigned" if recorded is None else "present_unverified"
        if recorded is not None:
            if not isinstance(recorded, str) or len(recorded) != 64 or any(c not in "0123456789abcdef" for c in recorded):
                signature = "invalid"
            elif key:
                expected = hmac.new(key.encode("utf-8"), digest.encode("ascii"), hashlib.sha256).hexdigest()
                signature = "verified" if _digest_matches(recorded, expected) else "invalid"
        verdict = _json_object(content["json"])
        _validate(verdict)
        if (dossier["schema_version"] != "wannado_drl_dossier_v1" or dossier["passed"] is not verdict["passed"]
                or _canonical_json(dossier["verdict"]) != _canonical_json(verdict)):
            raise ValueError("The dossier decision and evaluation JSON disagree.")
        findings = _findings(verdict)
        if _json_object(content["sarif"]) != _sarif(content["json"].decode("utf-8"), findings):
            raise ValueError("SARIF findings disagree with the evaluation JSON.")
        html = content["html"].decode("utf-8")
        if html.splitlines() != _render_html(verdict, findings, enhanced=_LAYOUT in html).splitlines():
            raise ValueError("The HTML decision does not represent the evaluation JSON.")
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        errors.append(str(exc))
    integrity_valid = not errors
    if signature == "invalid":
        errors.append("HMAC-SHA256 verification failed.")
    elif (require_signature or key is not None) and signature != "verified":
        errors.append("A signed packet and the correct nonempty signing key are required.")
    return {
        "valid": not errors, "integrity_valid": integrity_valid, "signature_status": signature,
        "gate_passed": verdict.get("passed") if not errors else None, "errors": errors,
    }, verdict


def verify_acceptance_report(
    out_dir: str | Path, *, signing_key: str | None = None, require_signature: bool = False,
) -> dict[str, Any]:
    """Check a moved packet without loading a policy or simulator. A blocked policy may have valid evidence."""
    result, _ = _inspect_packet(out_dir, signing_key, require_signature)
    return result


def _paired_rows(verdict: dict[str, Any]) -> dict[int, dict[str, Any]]:
    protocol = verdict["protocol"]
    rows = verdict["runs"]
    seeds = protocol["seeds"]
    n = protocol["episodes_per_seed"]
    if (not isinstance(seeds, list) or len(seeds) < 3 or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds) or type(n) is not int or n < 1
            or len(rows) != len(seeds) or {row["seed"] for row in rows} != set(seeds)):
        raise ValueError("Missing or inconsistent paired seed evidence.")
    environment_id = protocol.get("environment_sha256")
    if not isinstance(environment_id, str) or len(environment_id) != 64 or not protocol.get("reward_unit"):
        raise ValueError("Paired comparisons require recorded environment identity and reward units.")
    if (protocol["scope"] != "fixed_policy_environment_evaluation"
            or protocol["episode_seed_rule"] != "seed * episodes_per_seed + episode_index"
            or not isinstance(protocol["heuristic_supplied"], bool)):
        raise ValueError("Unknown paired evaluation protocol.")
    for row in rows:
        if row["episode_seed_start"] != row["seed"] * n or row["episodes"] != n:
            raise ValueError("Episode identifiers or rollout counts disagree with the protocol.")
        for policy in ("policy", "random", "heuristic"):
            values, reported = row[f"{policy}_returns"], row[f"{policy}_mean_return"]
            if policy == "heuristic" and not protocol["heuristic_supplied"]:
                if values is not None or reported is not None:
                    raise ValueError("Unexpected heuristic measurements.")
                continue
            if (not isinstance(values, list) or len(values) != n
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in values)
                    or type(reported) not in (float, int)
                    or not math.isclose(fmean(values), reported, rel_tol=1e-6, abs_tol=1e-8)):
                raise ValueError(f"Incomplete or inconsistent {policy} measurements for seed {row['seed']}.")
    return {row["seed"]: row for row in rows}


def compare_acceptance_reports(
    candidate_dir: str | Path, baseline_dir: str | Path, *, max_return_drop: float = 0.,
    signing_key: str | None = None, require_signature: bool = False,
) -> dict[str, Any]:
    """Gate paired mean episode returns per seed, with a tolerance in absolute environment reward units."""
    if not math.isfinite(max_return_drop) or max_return_drop < 0:
        raise ValueError("max_return_drop must be finite and nonnegative.")
    reasons: list[str] = []
    runs: list[dict[str, Any]] = []
    result = {"passed": False, "comparable": False, "reasons": reasons, "runs": runs, "max_return_drop": max_return_drop}
    current_check, current = _inspect_packet(candidate_dir, signing_key, require_signature)
    base_check, base = _inspect_packet(baseline_dir, signing_key, require_signature)
    for label, check in (("candidate", current_check), ("baseline", base_check)):
        reasons.extend(f"{label}: {error}" for error in check["errors"])
    if reasons:
        return result
    if not base["passed"]:
        reasons.append("The reference policy must have passed its acceptance gate.")
    if current["task"] != base["task"] or current.get("interface", {}).get("sha256") != base.get("interface", {}).get("sha256"):
        reasons.append("Task or interface source identity changed.")
    try:
        base_rows, current_rows = _paired_rows(base), _paired_rows(current)
        old_protocol = {**base["protocol"], "seeds": sorted(base_rows)}
        new_protocol = {**current["protocol"], "seeds": sorted(current_rows)}
        if _canonical_json(old_protocol) != _canonical_json(new_protocol):
            reasons.append("Evaluation protocol differs; check seeds, reward units, controls and episode counts.")
        else:
            for seed, old in base_rows.items():
                new = current_rows[seed]
                if any(old[k] != new[k] for k in ("random_returns", "heuristic_returns")):
                    reasons.append(f"Reference control episode returns changed for seed {seed}.")
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        reasons.append(f"Cannot pair the recorded episodes: {exc}")
        return result
    if reasons:
        return result
    result.update(
        comparable=True, reward_unit=base["protocol"]["reward_unit"],
        baseline_policy=base["policy"], candidate_policy=current["policy"],
    )
    if not current["passed"]:
        reasons.append("The candidate failed its acceptance gate.")
    for seed, old in base_rows.items():
        new = current_rows[seed]
        delta = fmean(b - a for a, b in zip(old["policy_returns"], new["policy_returns"], strict=True))
        runs.append({"seed": seed, "episodes": old["episodes"], "baseline_mean_return": old["policy_mean_return"],
                     "candidate_mean_return": new["policy_mean_return"], "paired_mean_return_delta": delta})
        if delta < -max_return_drop:
            reasons.append(f"Seed {seed} lost {-delta:.6g} mean return, exceeding {max_return_drop:g}.")
    result["passed"] = not reasons
    return result
