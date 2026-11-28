"""Command-line interface for the wannado-drl AI-Native DRL platform."""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from wannado.drl.agent_kit import install_agent_kit
from wannado.drl.audit import preflight_env
from wannado.drl.catalog.build_catalog import build_registry_json, query_catalog
from wannado.drl.cli_acceptance import add_acceptance_commands, run_acceptance_command
from wannado.drl.copilot import (
    build_arsenal_showcase,
    build_interactive_brief,
    explain_parameters,
    format_arsenal_overview,
    get_sota_lineage,
    recommend_algo_suite,
    scan_project,
)
from wannado.drl.deploy import export_policy_deployment
from wannado.drl.mdp import audit_mdp_spec, build_mdp_archetype
from wannado.drl.reporter import (
    build_algo_config,
    build_drl_dossier,
    compare_drl_verdicts,
    evaluate_drl_suite,
    export_citations,
    export_drl_sarif,
)
from wannado.drl.safety import evaluate_sim2real_envelope
from wannado.drl.workspace import eject_algo, scaffold_lab


def _load_interface_from_path(interface_path: str | Path) -> Any:
    """Dynamically load an isolated EnvInterface instance from drl_lab/interface.py."""
    iface_path = Path(interface_path).resolve()
    mod_spec = importlib.util.spec_from_file_location("_wannado_user_iface", iface_path)
    if mod_spec is None or mod_spec.loader is None:
        raise FileNotFoundError(f"Cannot load interface module at {iface_path}")
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod.load_env_interface()


def verify_interface_gate(
    interface_path: str | Path,
    *,
    algos: Sequence[str] = ("ppo",),
    external_policy_path: str | Path | None = None,
    sb3_algo: str | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    min_seeds: int = 3,
    timesteps: int | None = None,
    eval_episodes: int = 10,
    out_dir: str | Path = "./drl_lab/outputs",
    baseline_path: str | Path | None = None,
    sim2real: bool = False,
    sarif: bool = False,
    emit_dossier: bool = True,
    signing_key: str | None = None,
    max_iqm_drop_ratio: float = 0.05,
) -> tuple[bool, dict[str, Any]]:
    """Run Stage 1 Preflight+Probes -> Training/External Eval -> Stage 3 Audit -> Stage 4 Gate + Dossier."""
    if sim2real and external_policy_path is None:
        raise ValueError("Sim-to-Real verification requires an external policy.")
    iface = _load_interface_from_path(interface_path)
    pf = preflight_env(iface.env_or_factory, heuristic_fn=iface.heuristic_fn)
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    def save_evidence(v: dict[str, Any]) -> None:
        if sarif:
            v["sarif_path"] = str(out_root / "drl_audit.sarif.json")
        if emit_dossier:
            v["dossier_path"] = str(out_root / "drl_conformity_dossier.json")
        (out_root / "verification_verdict.json").write_text(
            json.dumps(v, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if sarif:
            export_drl_sarif(v, v["sarif_path"])
        if emit_dossier:
            build_drl_dossier(out_root, verdict=v, sim2real_report=v.get("sim2real"),
                              baseline_comparison=v.get("baseline_comparison"), signing_key=signing_key)

    def cost_metric(runs: list[dict[str, Any]]) -> dict[str, Any]:
        costs = [(run.get("eval_stats") or {}).get("mean_cost") for run in runs]
        measured = [float(cost) for cost in costs if cost is not None]
        if not measured:
            return {}
        return {"mean_episode_cost": sum(measured) / len(measured) if len(measured) == len(costs) else None}

    if not pf.ok:
        verdict: dict[str, Any] = {
            "passed": False,
            "stage_failed": "stage1_preflight_and_probes",
            "errors": list(pf.errors),
            "warnings": list(pf.warnings),
            "preflight": pf.to_dict(),
            "failed_algos": {},
        }
        save_evidence(verdict)
        return False, verdict

    algo_configs: dict[str, Any] = {}
    if timesteps is not None:
        for aid in algos:
            cfg_obj = build_algo_config(aid, total_timesteps=int(timesteps), eval_episodes=int(eval_episodes))
            if cfg_obj is not None:
                algo_configs[aid] = cfg_obj

    ext_map = (
        {"external_policy": Path(external_policy_path)}
        if external_policy_path is not None
        else None
    )
    if ext_map is not None and sb3_algo:
        from wannado.drl.audit.external_adapter import _load_external_artifact

        ext_map = {"external_policy": _load_external_artifact(external_policy_path, sb3_algo=sb3_algo)}

    report = evaluate_drl_suite(
        iface.env_or_factory,
        algos=list(algos),
        seeds=list(seeds),
        min_seeds=int(min_seeds),
        algo_configs=algo_configs or None,
        external_policies=ext_map,
        eval_episodes=int(eval_episodes),
        mdp_spec=getattr(iface, "mdp_spec", None),
        heuristic_fn=iface.heuristic_fn,
        preflight_report=pf,
        task_name=str(getattr(iface, "task_name", "DRLVerifyGate")),
        domain=str(getattr(iface, "domain", "control")),
        run_preflight=False,
        run_audit=True,
    )
    saved_files = report.save(out_root)
    failed_algos = {
        s.algo_id: list(s.audit.red_flags)
        for s in report.algo_summaries
        if s.audit is not None and not s.audit.passed
    }

    sim2real_dict: dict[str, Any] | None = None
    if sim2real and ext_map is not None and "external_policy" in ext_map:
        from wannado.drl.audit.external_adapter import wrap_external_policy

        wrapped = wrap_external_policy(ext_map["external_policy"], iface.env_or_factory)
        s2r_rep = evaluate_sim2real_envelope(iface.env_or_factory, wrapped, num_episodes=max(3, min(8, int(eval_episodes))))
        sim2real_dict = s2r_rep.to_dict()
        if not s2r_rep.passed:
            failed_algos.setdefault("external_policy", []).extend(s2r_rep.red_flags)

    passed = len(report.algo_summaries) > 0 and len(failed_algos) == 0
    stage_failed: str | None = None if passed else "stage3_rigor_audit"

    verdict = {
        "passed": passed,
        "stage_failed": stage_failed,
        "preflight_ok": True,
        "failed_algos": failed_algos,
        "algorithms": {
            s.algo_id: {
                "seed_stats": s.seed_stats,
                **cost_metric(s.seed_runs),
                "audit_passed": (s.audit.passed if s.audit is not None else True),
                "red_flags": (list(s.audit.red_flags) if s.audit is not None else []),
            }
            for s in report.algo_summaries
        },
        "pairwise_improvement": report.pairwise_improvement_probabilities(),
        "saved_files": {k: str(v) for k, v in saved_files.items()},
        **({"sim2real": sim2real_dict} if sim2real_dict is not None else {}),
    }

    baseline_cmp: dict[str, Any] | None = None
    if baseline_path is not None:
        base_verdict = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        baseline_cmp = compare_drl_verdicts(verdict, base_verdict, max_iqm_drop_ratio=max_iqm_drop_ratio)
        verdict["baseline_comparison"] = baseline_cmp
        if baseline_cmp["regression_detected"]:
            passed = False
            verdict["passed"] = False
            if verdict["stage_failed"] is None:
                verdict["stage_failed"] = "baseline_regression_gate"

    save_evidence(verdict)
    return passed, verdict


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wannado-drl",
        description="AI-Native CleanRL-style DRL platform with Stage 0 MDP co-design, multi-lib adapters, and anti-fake-convergence auditing.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. inspect
    p_inspect = sub.add_parser("inspect", help="Scan a project directory, infer RL/simulator mode, and surface Stage 0 MDP brief.")
    p_inspect.add_argument("project_dir", nargs="?", default=".")
    p_inspect.add_argument("--goal", default="standard", choices=["learning", "sanity", "standard", "paper_sota"])
    p_inspect.add_argument("--json", action="store_true", dest="as_json")

    # 2. intake
    p_intake = sub.add_parser("intake", help="Generate & audit a Stage 0 MDP Spec (mdp_spec.json) from a domain archetype.")
    p_intake.add_argument(
        "--archetype",
        default="custom_sim",
        choices=[
            "custom_sim",
            "wireless_scheduling",
            "continuous_control",
            "multi_agent_coop",
            "reasoning_sequence",
            "offline_control",
            "finance_portfolio_risk",
            "clinical_offline_safety",
            "cyber_attack_defense",
        ],
    )
    p_intake.add_argument("--name", default=None, help="Optional problem name.")
    p_intake.add_argument("--out", default="./drl_lab/mdp_spec.json", help="Output path for mdp_spec.json.")
    p_intake.add_argument("--json", action="store_true", dest="as_json")

    # 3. catalog
    p_cat = sub.add_parser("catalog", help="Search the 30-algorithm DRL metadata catalog across 8 families.")
    p_cat.add_argument("--family", default=None)
    p_cat.add_argument("--paradigm", default=None)
    p_cat.add_argument("--tier", default=None)
    p_cat.add_argument("--action-space", default=None)
    p_cat.add_argument("--rebuild", action="store_true")
    p_cat.add_argument("--json", action="store_true", dest="as_json")

    # 4. lineage
    p_lin = sub.add_parser("lineage", help="Inspect algorithm evolution chains from tabular classics to frontier RL.")
    p_lin.add_argument("--family", default=None)
    p_lin.add_argument("--action-space", default=None)
    p_lin.add_argument("--json", action="store_true", dest="as_json")

    # 5. recommend
    p_rec = sub.add_parser("recommend", help="Recommend an algorithm suite and novice parameter guide.")
    p_rec.add_argument("--action-space", default="discrete")
    p_rec.add_argument("--goal", default="standard", choices=["learning", "sanity", "standard", "paper_sota"])
    p_rec.add_argument("--partial-obs", action="store_true")
    p_rec.add_argument("--action-mask", action="store_true")
    p_rec.add_argument("--offline", action="store_true")
    p_rec.add_argument("--human-demos", action="store_true")
    p_rec.add_argument("--constrained", action="store_true")
    p_rec.add_argument("--risk-sensitive", action="store_true")
    p_rec.add_argument("--num-agents", type=int, default=1)
    p_rec.add_argument("--json", action="store_true", dest="as_json")

    # 6. cite
    p_cite = sub.add_parser("cite", help="Export verified BibTeX/IEEE/APA citations for algorithms and optimizations.")
    p_cite.add_argument("algo_ids", nargs="+")
    p_cite.add_argument("--format", default="bibtex", choices=["bibtex", "ieee", "apa"])
    p_cite.add_argument("--include-audit-refs", action="store_true")
    p_cite.add_argument("--opt", nargs="*", default=None, help="Explicit optimization IDs (from OPTIMIZATION_PROVENANCE).")
    p_cite.add_argument("--no-optimizations", action="store_true", help="Export primary algorithm citations only.")

    # 7. eject
    p_eject = sub.add_parser("eject", help="Copy ONE CleanRL-style single-file algorithm into drl_lab/algos/ for custom edits.")
    p_eject.add_argument("algo_id")
    p_eject.add_argument("--dest", default="./drl_lab/algos")
    p_eject.add_argument("--name", default=None)
    p_eject.add_argument("--overwrite", action="store_true")

    # 8. scaffold
    p_scaf = sub.add_parser("scaffold", help="Generate non-intrusive external drl_lab/ plug-in harness.")
    p_scaf.add_argument("--dir", default="./drl_lab", dest="target_dir")
    p_scaf.add_argument("--archetype", default="custom_sim")
    p_scaf.add_argument("--mode", default="custom_sim")
    p_scaf.add_argument("--name", default=None)
    p_scaf.add_argument("--overwrite", action="store_true")

    # 9. preflight
    p_pf = sub.add_parser("preflight", help="Run Stage 1 MDP Preflight & Random/Heuristic Baselines on an interface.py.")
    p_pf.add_argument("--interface", default="./drl_lab/interface.py", dest="interface_path")
    p_pf.add_argument("--json", action="store_true", dest="as_json")

    # 10. init-agent
    p_init = sub.add_parser("init-agent", help="Install universal AGENTS.md / Agent Skills rules + IDE adapters.")
    p_init.add_argument("--dir", default=".", dest="project_dir")
    p_init.add_argument("--ide", default="all", choices=["all", "universal", "cursor", "antigravity", "claude", "codex"])

    # 11. arsenal
    p_ars = sub.add_parser("arsenal", help="Display versioned wannado-drl RL arsenal (Classics -> 2025 Frontier SOTA).")
    p_ars.add_argument("--json", action="store_true", dest="as_json")

    add_acceptance_commands(sub)

    # 12. verify (machine-verifiable AI gate)
    p_ver = sub.add_parser(
        "verify",
        help="Run hard end-to-end verification gate (Preflight + Leakage Probes -> Train/External Policy -> Rigor Audit -> Report).",
    )
    p_ver.add_argument("--interface", default="./drl_lab/interface.py", dest="interface_path")
    p_ver.add_argument("--algos", nargs="*", help="Training controls to run. Defaults to PPO only when no external policy is supplied.")
    p_ver.add_argument("--policy", default=None, dest="external_policy_path", help="Optional .pt/.pth PolicyBundle or SB3 .zip model to audit.")
    p_ver.add_argument("--sb3-algo", default=None, help="Optional SB3 class hint (PPO/SAC/TD3/DQN/A2C) for .zip archives.")
    p_ver.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p_ver.add_argument("--min-seeds", type=int, default=3)
    p_ver.add_argument("--timesteps", type=int, default=None)
    p_ver.add_argument("--eval-episodes", type=int, default=10)
    p_ver.add_argument("--out", default="./drl_lab/outputs", dest="out_dir")
    p_ver.add_argument("--baseline", default=None, dest="baseline_path", help="Previous verification_verdict.json for PR regression gating.")
    p_ver.add_argument("--sim2real", action="store_true", help="Run Sim-to-Real robustness envelope on external policy.")
    p_ver.add_argument("--sarif", action="store_true", help="Emit SARIF 2.1.0 audit report (drl_audit.sarif.json).")
    p_ver.add_argument("--no-dossier", action="store_true", help="Skip generating signed drl_conformity_dossier.json.")
    p_ver.add_argument("--signing-key", default=None, help="Optional HMAC-SHA256 signing key for drl_conformity_dossier.json.")
    p_ver.add_argument("--json", action="store_true", dest="as_json")

    # 13. export (fused TorchScript / ONNX deployment)
    p_exp = sub.add_parser("export", help="Export a saved PolicyBundle fused with obs_rms + bounds/masks to TorchScript/ONNX.")
    p_exp.add_argument("--policy", required=True, help="Path to saved PolicyBundle (.pt/.pth).")
    p_exp.add_argument("--out", default="./drl_lab/deploy", dest="out_dir")
    p_exp.add_argument("--formats", nargs="+", default=["torchscript", "onnx"])
    p_exp.add_argument("--include-action-mask", action="store_true")
    p_exp.add_argument("--strict-onnx", action="store_true")
    p_exp.add_argument("--json", action="store_true", dest="as_json")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command in {"accept", "review", "handoff"}:
        return run_acceptance_command(args)

    if args.command == "inspect":
        scan = scan_project(args.project_dir)
        brief = build_interactive_brief(project_scan=scan, goal=args.goal)
        if args.as_json:
            print(json.dumps(brief, indent=2, ensure_ascii=False))
        else:
            print(scan.format_summary())
            ars = brief["arsenal_showcase"]
            print(f"\n[wannado-drl v{ars['version']} Arsenal]")
            print(f"  {ars['headline']}")
            print(f"  Classic Foundations : {', '.join(ars['era_breakdown']['classic_foundations'])}")
            print(f"  Frontier SOTA (2025): {', '.join(ars['era_breakdown']['frontier_sota'])}")

            dlg = brief["goal_confirmation_dialog"]
            print("\n[Goal Confirmation Dialog]")
            print(f"  AI Understanding : {dlg['ai_understanding_summary']}")
            print(f"  Question         : {dlg['dialog_1_confirm_goal']['question']}")
            for idx, opt in enumerate(dlg["dialog_1_confirm_goal"]["options"], start=1):
                print(f"    [{idx}] {opt['label']}")
            print(f"  If [2] chosen    : {dlg['dialog_2_one_sentence_prompt']['prompt']}")

            rec = brief["recommended_suite"]
            print(f"\n[Recommended '{args.goal}' Suite ({rec['paradigm']}, action_space='{rec['action_space']}')]")
            print(f"  Run Lineup   : {', '.join(rec['algos'])}")
            print(f"  Classic Pool : {', '.join(rec['classic_baselines'])} | Frontier SOTA Pool: {', '.join(rec['frontier_sota'])}")
            print(f"  Rationale    : {rec['rationale']}")

            print("\n[Stage 0 MDP Intake Questions]")
            for q in brief["stage0_mdp_intake"]["mdp_questions"]:
                print(f"  - {q['prompt']}")
                print(f"    Plain idea: {q['plain_analogy']}")
                print(f"    Pitfall   : {q['pitfall_warning']}")

            print("\n[Stage 2 Zero-Jargon Settings & Data Storage Choices]")
            for q in brief["questions_to_ask_user"]:
                print(f"  - {q['parameter']} ({q.get('terminology', q['parameter'])})")
                print(f"    Plain analogy : {q['plain_analogy']}")
                if q.get("equivalent_to"):
                    print(f"    Equivalent to : {q['equivalent_to']}")
                print(f"    Trade-off     : {q['if_higher_vs_lower']}")
                for opt in q.get("options", []):
                    print(f"      * {opt.get('label', str(opt))}")

            eta = brief["runtime_estimate"]
            print(f"\n[Hardware ETA Forecast] device={eta['device']}, ~{eta['total_seconds']:.1f}s total — {eta['advisory']}")
        return 0

    if args.command == "arsenal":
        if args.as_json:
            print(json.dumps(build_arsenal_showcase(), indent=2, ensure_ascii=False))
        else:
            print(format_arsenal_overview())
        return 0

    if args.command == "intake":
        spec = build_mdp_archetype(args.archetype, problem_name=args.name)
        audit = audit_mdp_spec(spec)
        out_path = spec.save(args.out)
        payload = {"saved_to": str(out_path), "mdp_spec": spec.to_dict(), "audit": audit.to_dict()}
        if args.as_json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(spec.format_formal_mdp())
            print(f"\nSaved MDP Spec to: {out_path} (audit ok={audit.ok})")
        return 0

    if args.command == "catalog":
        if args.rebuild:
            build_registry_json()
        cards = query_catalog(
            family=args.family,
            paradigm=args.paradigm,
            tier=args.tier,
            action_space=args.action_space,
        )
        if args.as_json:
            print(json.dumps(cards, indent=2, ensure_ascii=False))
        else:
            print(f"Matched {len(cards)} algorithms:")
            for c in cards:
                print(f"  [{c['tier']}][{c['family']}] {c['id']:<16s} ({c['paradigm']}) — {c['summary_plain']}")
        return 0

    if args.command == "lineage":
        entries = get_sota_lineage(family=args.family, action_space=args.action_space)
        if args.as_json:
            print(json.dumps(entries, indent=2, ensure_ascii=False))
        else:
            for e in entries:
                print(f"  [{e['year']}][{e['tier']}][{e['family']}] {e['id']:<15s} | {e['evolution_path']}")
                print(f"      -> {e['diff_from_parent']}")
        return 0

    if args.command == "recommend":
        suite = recommend_algo_suite(
            action_space=args.action_space,
            goal=args.goal,
            partial_observability=args.partial_obs,
            has_invalid_actions=args.action_mask,
            is_offline_only=args.offline,
            has_human_demos=args.human_demos,
            has_constraints=args.constrained,
            risk_sensitive=args.risk_sensitive,
            num_agents=args.num_agents,
        )
        payload = {"recommended_suite": suite.to_dict(), "parameter_guide": explain_parameters()}
        if args.as_json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"Suite ({suite.goal} | {suite.paradigm}): {suite.algos}")
            print(f"Rationale: {suite.rationale}")
        return 0

    if args.command == "cite":
        print(
            export_citations(
                args.algo_ids,
                fmt=args.format,
                include_audit_refs=args.include_audit_refs,
                include_optimizations=not args.no_optimizations,
                optimization_ids=args.opt,
            )
        )
        return 0

    if args.command == "eject":
        dest = eject_algo(args.algo_id, dest_dir=args.dest, custom_name=args.name, overwrite=args.overwrite)
        print(f"Ejected CleanRL single-file algorithm to: {dest}")
        return 0

    if args.command == "scaffold":
        written = scaffold_lab(
            target_dir=args.target_dir,
            archetype=args.archetype,
            mode=args.mode,
            problem_name=args.name,
            overwrite=args.overwrite,
        )
        print(f"Scaffolded isolated drl_lab workspace under {Path(args.target_dir).resolve()}:")
        for rel, path in written.items():
            print(f"  - {rel}: {path}")
        return 0

    if args.command == "preflight":
        iface = _load_interface_from_path(args.interface_path)
        pf = preflight_env(iface.env_or_factory, heuristic_fn=iface.heuristic_fn)
        if args.as_json:
            print(json.dumps(pf.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(pf.format_report())
        return 0 if pf.ok else 1

    if args.command == "verify":
        if args.sim2real and args.external_policy_path is None:
            parser.error("--sim2real requires --policy.")
        passed, verdict = verify_interface_gate(
            args.interface_path,
            algos=args.algos if args.algos is not None else (() if args.external_policy_path else ("ppo",)),
            external_policy_path=args.external_policy_path,
            sb3_algo=args.sb3_algo,
            seeds=args.seeds,
            min_seeds=args.min_seeds,
            timesteps=args.timesteps,
            eval_episodes=args.eval_episodes,
            out_dir=args.out_dir,
            baseline_path=args.baseline_path,
            sim2real=args.sim2real,
            sarif=args.sarif,
            emit_dossier=not args.no_dossier,
            signing_key=args.signing_key,
        )
        if args.as_json:
            print(json.dumps(verdict, indent=2, ensure_ascii=False))
        else:
            status = "PASS" if passed else "FAIL"
            print(f"[wannado-drl Verify Gate: {status}] out={Path(args.out_dir).resolve()}")
            if verdict.get("stage_failed"):
                print(f"  Stage Failed: {verdict['stage_failed']}")
            if verdict.get("errors"):
                for err in verdict["errors"]:
                    print(f"  Error: {err}")
            for aid, info in (verdict.get("algorithms") or {}).items():
                st = info["seed_stats"]
                print(
                    f"  - {aid}: IQM={st['iqm']:.2f} [{st.get('iqm_ci_low', st['iqm']):.2f}, "
                    f"{st.get('iqm_ci_high', st['iqm']):.2f}], audit_passed={info['audit_passed']}, flags={info['red_flags']}"
                )
        return 0 if passed else 1

    if args.command == "export":
        rep = export_policy_deployment(
            args.policy,
            args.out_dir,
            formats=args.formats,
            include_action_mask=args.include_action_mask,
            strict_onnx=args.strict_onnx,
        )
        if args.as_json:
            print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"[wannado-drl Export] passed={rep.passed}, formats={rep.formats_exported}, max_abs_diff={rep.max_abs_diff}, p50={rep.latency_p50_us}us -> {args.out_dir}")
        return 0 if rep.passed else 1

    if args.command == "init-agent":
        written = install_agent_kit(project_dir=args.project_dir, ide=args.ide)
        print(f"Installed wannado-drl AI Co-Pilot skill/rules for ide='{args.ide}':")
        for role, path in written.items():
            print(f"  - {role}: {path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
