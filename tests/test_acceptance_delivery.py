import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html.parser import HTMLParser

import pytest

from wannado.drl.reporter.acceptance import write_acceptance_report
from wannado.drl.reporter.dossier import verify_drl_dossier_integrity


def _evidence(passed=True):
    return {
        "schema_version": "wannado.drl.policy_acceptance.v1",
        "passed": passed, "stage": "policy_evaluation", "task": 'Dispatch <script>"job"</script>',
        "policy": {"source": "candidate.pt", "backend": "torch_module:Dispatch", "sha256": "c"*64},
        "interface": {"source": "dispatch.py", "sha256": "d"*64},
        "protocol": {"seeds": [9, 12], "episodes_per_seed": 4, "scope": "fixed_policy_environment_evaluation"},
        "preflight": {"passed": True},
        "runs": [
            {"seed": s, "episode_seed_start": s*4, "policy_mean_return": 3.5 if passed else -1.125,
             "random_mean_return": 0.25, "heuristic_mean_return": None, "mean_cost": None,
             "task_metrics": {}, "passed": passed, "red_flags": [] if passed else ["below_control"]}
            for s in (9, 12)
        ],
        "summary": {"seed_stats": {"iqm": 3.5 if passed else -1.125}, "seed_count": 2, "episodes_evaluated": 8},
        "red_flags": [] if passed else ["below_control"],
        "recommendations": [] if passed else ["Inspect queue cost < demand in interface.py"],
    }


@pytest.mark.parametrize("passed", [True, False])
def test_portable_packet_links_and_findings(tmp_path, passed):
    verdict = _evidence(passed)
    packet = tmp_path / "packet"
    paths = write_acceptance_report(verdict, packet, signing_key="buyer-key")
    assert set(packet.iterdir()) == set(paths.values())
    assert json.loads(paths["json"].read_text()) == verdict
    assert verify_drl_dossier_integrity(paths["dossier"], signing_key="buyer-key") == (True, [])
    assert not verify_drl_dossier_integrity(paths["dossier"], signing_key="other")[0]
    html = paths["html"].read_text()
    assert "Not measured" in html and "Independent training runs" in html
    assert "&lt;script&gt;" in html and "<script>" not in html
    links = []

    class Reader(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "a":
                links.append(dict(attrs)["href"])

    Reader().feed(html)
    assert {packet / ref for ref in links} == {paths[k] for k in ("json", "sarif", "dossier")}
    sarif = json.loads(paths["sarif"].read_text())
    assert sarif["version"] == "2.1.0"
    run = sarif["runs"][0]
    assert run["properties"]["evidence_sha256"] == sha256(paths["json"].read_bytes()).hexdigest()
    if passed:
        assert "3.5" in html and run["results"] == []
    else:
        assert "Blocked" in html and "-1.125" in html and "queue cost &lt; demand" in html
        assert [f["ruleId"] for f in run["results"]] == ["below_control"] * 2
        assert [f["locations"][0]["logicalLocations"][0]["fullyQualifiedName"]
                for f in run["results"]] == ["runs[0].red_flags", "runs[1].red_flags"]
    paths["html"].write_text("modified")
    assert not verify_drl_dossier_integrity(paths["dossier"], signing_key="buyer-key")[0]


def test_interrupted_or_inconsistent_evaluation_does_not_publish_partial_pass(tmp_path):
    target = tmp_path / "pending"
    verdict = _evidence()
    verdict["runs"].pop()
    with pytest.raises(ValueError, match="every requested seed"):
        write_acceptance_report(verdict, target)
    verdict = _evidence(False)
    verdict.update(stage="preflight", runs=[], red_flags=["bad_action_mask"])
    verdict["summary"] = {"episodes_evaluated": 0, "seed_stats": {}}
    paths = write_acceptance_report(verdict, target)
    assert "Evaluation did not produce a seed result" in paths["html"].read_text()
    assert json.loads(paths["sarif"].read_text())["runs"][0]["results"][0]["ruleId"] == "bad_action_mask"
    target2 = tmp_path / "incomplete"
    del verdict["protocol"]["episodes_per_seed"]
    with pytest.raises(KeyError):
        write_acceptance_report(verdict, target2)
    assert list(tmp_path.iterdir()) == [target]


def test_parallel_publication_and_existing_empty_directory(tmp_path):
    out_dir = tmp_path / "packet"
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(write_acceptance_report, _evidence(), out_dir) for _ in range(4)]
    assert sum(job.exception() is None for job in jobs) == 1
    assert all(job.exception() is None or isinstance(job.exception(), OSError) for job in jobs)
    assert verify_drl_dossier_integrity(out_dir / "drl_conformity_dossier.json")[0]
    assert list(tmp_path.iterdir()) == [out_dir]
    reserved = tmp_path / "customer-data"
    reserved.mkdir()
    with pytest.raises(FileExistsError):
        write_acceptance_report(_evidence(), reserved)
    assert not list(reserved.iterdir())


def _paired():
    import copy
    verdict = _evidence()
    verdict["protocol"].update(seeds=[9, 12, 16], episodes_per_seed=2, reward_unit="EUR / day", heuristic_supplied=False,
                               episode_seed_rule="seed * episodes_per_seed + episode_index",
                               environment_sha256="e" * 64, max_episode_steps=24)
    verdict["runs"].append(copy.deepcopy(verdict["runs"][1]))
    verdict["runs"][-1]["seed"] = 16
    for row in verdict["runs"]:
        row.update(episodes=2, episode_seed_start=row["seed"]*2, random_returns=[0., 0.5],
                   policy_returns=[3., 4.], heuristic_returns=None, task_metrics={"fill_rate": .875})
    verdict["summary"].update(seed_count=3, episodes_evaluated=6)
    return verdict


def test_review_is_portable_and_separates_decision_from_authentication(tmp_path, monkeypatch):
    from wannado.drl.reporter.acceptance import verify_acceptance_report

    monkeypatch.delenv("WANNADO_DRL_SIGNING_KEY", raising=False)
    old = tmp_path / "original"
    paths = write_acceptance_report(_evidence(False), old, signing_key="team")
    assert paths["dossier"].is_file()
    moved = old.rename(tmp_path / "from-supplier")
    inspected = verify_acceptance_report(moved)
    assert inspected["valid"] and inspected["signature_status"] == "present_unverified" and inspected["gate_passed"] is False
    bad = verify_acceptance_report(moved, signing_key="wrong")
    assert bad["integrity_valid"] and not bad["valid"] and bad["signature_status"] == "invalid"
    assert not verify_acceptance_report(moved, require_signature=True)["valid"]
    assert verify_acceptance_report(moved, signing_key="team", require_signature=True)["valid"]
    file = moved / "review.html"
    outside = tmp_path / "elsewhere"
    file.rename(outside)
    file.symlink_to(outside)
    assert not verify_acceptance_report(moved, signing_key="team")["valid"]


def test_closed_inventory_and_semantically_bound_packet(tmp_path):
    from wannado.drl.reporter.acceptance import verify_acceptance_report
    from wannado.drl.reporter.dossier import build_drl_dossier

    verdict = _paired()
    root = tmp_path / "bundle"
    paths = write_acceptance_report(verdict, root)
    html = paths["html"].read_text()
    assert "fill_rate" in html and "0.875" in html and "EUR / day" in html
    extra = root / "unspecified.json"
    extra.write_text("{}")
    assert not verify_acceptance_report(root)["valid"]
    extra.unlink()
    paths["html"].write_text(html.replace("0.875", "1.000"))
    build_drl_dossier(root, verdict=verdict)
    assert not verify_acceptance_report(root)["valid"]
    paths["html"].write_text(html)
    paths["sarif"].write_text('{"version":"2.1.0","runs":[]}')
    build_drl_dossier(root, verdict=verdict)
    assert not verify_acceptance_report(root)["valid"]


def test_paired_release_decision_allows_new_policy_and_blocks_lost_return(tmp_path):
    from wannado.drl.reporter.acceptance import compare_acceptance_reports

    base, current = _paired(), _paired()
    current["policy"]["sha256"] = "f" * 64
    current["runs"][2].update(policy_returns=[2., 4.], policy_mean_return=3.)
    write_acceptance_report(base, tmp_path / "reference")
    write_acceptance_report(current, tmp_path / "latest")
    paths = (tmp_path / "latest", tmp_path / "reference")
    compared = compare_acceptance_reports(*paths)
    assert compared["comparable"] and not compared["passed"]
    assert [row["paired_mean_return_delta"] for row in compared["runs"]] == [0., 0., -.5]
    assert compare_acceptance_reports(*paths, max_return_drop=.5)["passed"]


@pytest.mark.parametrize("change", ["control", "units", "env", "raw", "reference_hold", "hash", "seeds"])
def test_comparison_rejects_incommensurable_evidence(tmp_path, change):
    from wannado.drl.reporter.acceptance import compare_acceptance_reports

    base, current = _paired(), _paired()
    if change == "control":
        current["runs"][0]["random_returns"].reverse()  # Equal means, distinct paired episode records.
    elif change == "units":
        current["protocol"]["reward_unit"] = "USD / hour"
    elif change == "env":
        current["protocol"]["environment_sha256"] = "8" * 64
    elif change == "raw":
        current["runs"][0]["policy_returns"] = []
    elif change == "reference_hold":
        base.update(passed=False, stage="policy_evaluation", red_flags=["failed"])
    elif change == "hash":
        current["interface"]["sha256"] = "a"*64
    else:
        current["protocol"]["seeds"][0] += 1
        current["runs"][0]["seed"] += 1
        current["runs"][0]["episode_seed_start"] += 2
    write_acceptance_report(base, tmp_path / "base")
    write_acceptance_report(current, tmp_path / "current")
    result = compare_acceptance_reports(tmp_path / "current", tmp_path / "base")
    assert not result["comparable"] and not result["passed"] and result["reasons"] and not result["runs"]


def test_simulator_stress_results_show_observed_cost_coverage_and_thresholds(tmp_path):
    from wannado.drl.reporter.acceptance import verify_acceptance_report

    verdict = _paired()
    verdict["protocol"]["stress_requested"] = True
    verdict["stress"] = {
        "passed": False, "scope": "simulation_only", "hardware_tested": False, "red_flags": ["cost_limit"],
        "thresholds": {"min_retention_ratio": .65, "max_episode_cost": 2.5},
        "runs": [{"seed": 9, "scenarios": [{"name": "Demand <burst>", "retention_ratio": .83,
                                           "max_episode_cost": 4.5, "cost_steps": 20, "observed_steps": 24}]}],
    }
    verdict.update(passed=False, red_flags=["cost_limit"], stage="simulation_stress")
    packet = tmp_path / "review"
    report = write_acceptance_report(verdict, packet, signing_key="buyer")
    html = report["html"].read_text()
    assert "Simulator stress · Blocked" in html and "Demand &lt;burst&gt;" in html
    assert "20 / 24" in html and "2.5" in html and "4.5" in html
    assert verify_acceptance_report(packet, signing_key="buyer")["valid"]
