"""Command-line entry points for fixed-policy acceptance, receipt review and replay handoff."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def add_acceptance_commands(sub: argparse._SubParsersAction[Any]) -> None:
    accept = sub.add_parser("accept", help="Audit a fixed policy without training and write an offline review package.")
    target = accept.add_mutually_exclusive_group(required=True)
    target.add_argument("--interface", type=Path, help="Trusted Python file with make_env() and make_policy().")
    target.add_argument("--example", choices=["inventory"], help="Run the included 28-day inventory simulation.")
    accept.add_argument("--policy", type=Path, help="Use a saved PolicyBundle or SB3 .zip instead of make_policy().")
    accept.add_argument("--sb3-algo", help="Optional SB3 class for an existing .zip, such as PPO or SAC.")
    accept.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Independent evaluation seed blocks.")
    accept.add_argument("--episodes", type=int, default=10, help="Evaluation episodes per seed and policy.")
    accept.add_argument("--normalization", type=Path, help="Frozen vector observation normalization JSON from training.")
    accept.add_argument("--max-episode-steps", type=int, default=10000,
                        help="Fail an unterminated episode that exceeds this bound.")
    accept.add_argument("--stress", action="store_true", help="Evaluate perturbations in a declared simulation_only environment.")
    accept.add_argument("--cost-limit", type=float, help="With --stress, reject missing step costs and episodes exceeding this cumulative budget.")
    accept.add_argument("--out", type=Path, required=True, help="New evidence directory. Existing output is preserved.")
    accept.add_argument("--signing-key-env", metavar="NAME", help="Read the optional HMAC secret from this environment variable.")
    accept.add_argument("--json", action="store_true", dest="as_json")

    review = sub.add_parser("review", help="Verify a received acceptance package or compare it with a matched baseline.")
    review.add_argument("directory", type=Path, help="Directory containing acceptance.json and its manifest.")
    review.add_argument("--source-review", type=Path, help="Authenticate a handoff against the originating acceptance package.")
    review.add_argument("--baseline", type=Path, help="Previously accepted reference package.")
    review.add_argument("--max-return-drop", type=float, default=0.0, help="Allowed per-seed mean return drop in reward units.")
    review.add_argument("--require-signature", action="store_true", help="Require an authenticated HMAC.")
    review.add_argument("--signing-key-env", metavar="NAME", help="Read the verification key from the named environment variable.")
    review.add_argument("--json", action="store_true", dest="as_json")

    handoff = sub.add_parser("handoff", help="Bind an accepted PolicyBundle and offline replay to a signed TorchScript package.")
    handoff.add_argument("--review", type=Path, required=True, help="Signed acceptance directory for this checkpoint.")
    handoff.add_argument("--policy", type=Path, required=True, help="The accepted single-agent PolicyBundle.")
    handoff.add_argument("--replay", type=Path, required=True, help="Recorded .npz containing observations and optional action_masks.")
    handoff.add_argument("--out", type=Path, required=True, help="New destination for simulator or shadow deployment.")
    handoff.add_argument("--require-stress", action="store_true", help="Require a passing simulation stress evaluation in the source review.")
    handoff.add_argument("--signing-key-env", required=True, metavar="NAME", help="Name of the environment variable with the HMAC key.")
    handoff.add_argument("--json", action="store_true", dest="as_json")


def _input_error(args: argparse.Namespace, message: str) -> int:
    print(json.dumps({"error": message}) if args.as_json else message)
    return 2


def run_acceptance_command(args: argparse.Namespace) -> int:
    if args.command == "accept":
        from wannado.drl.audit.policy_acceptance import run_policy_acceptance
        from wannado.drl.reporter.acceptance import write_acceptance_report

        interface = args.interface
        if args.example == "inventory":
            from wannado.drl.workspace import inventory_example

            interface = Path(inventory_example.__file__)
        try:
            if args.out.exists():
                raise FileExistsError(f"Choose a new --out directory. Already exists: {args.out}")
            key = os.environ.get(args.signing_key_env) if args.signing_key_env else None
            if args.signing_key_env and not key:
                raise ValueError(f"Set the requested signing variable {args.signing_key_env} before running acceptance.")
            verdict = run_policy_acceptance(interface, policy_path=args.policy, seeds=args.seeds,
                                            episodes=args.episodes, sb3_algo=args.sb3_algo,
                                            normalization_path=args.normalization, max_episode_steps=args.max_episode_steps,
                                            stress=args.stress, cost_limit=args.cost_limit)
            paths = write_acceptance_report(verdict, args.out, signing_key=key)
        except (OSError, ValueError, TypeError, ImportError, RuntimeError, AttributeError) as exc:
            if args.as_json:
                print(json.dumps({"passed": False, "stage": "input_or_delivery", "error": str(exc)}))
            else:
                print(f"Acceptance could not finish. {exc}", file=sys.stderr)
            return 2
        if args.as_json:
            print(json.dumps({"verdict": verdict, "files": {k: str(v) for k, v in paths.items()}}, allow_nan=False))
        else:
            decision = "PASS" if verdict["passed"] else "HOLD"
            print(f"{decision}  {verdict['task']}")
            for flag in verdict["red_flags"]:
                print(f"  - {flag}")
            print(f"Review: {paths['html']}")
        return 0 if verdict["passed"] else 1

    if args.command == "handoff":
        from wannado.drl.deploy.handoff import export_accepted_policy

        key = os.environ.get(args.signing_key_env)
        if not key:
            return _input_error(args, f"Set the trusted verification and signing key in {args.signing_key_env}.")
        try:
            package = export_accepted_policy(args.review, args.policy, args.replay, args.out,
                                             signing_key=key, require_stress=args.require_stress)
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            print(json.dumps({"passed": False, "error": str(exc)}) if args.as_json else f"HOLD  {exc}")
            return 1
        print(json.dumps(package, allow_nan=False) if args.as_json else f"Replay parity passed. Handoff: {args.out}")
        return 0

    if args.command == "review":
        from wannado.drl.reporter.acceptance import compare_acceptance_reports, verify_acceptance_report

        key = os.environ.get(args.signing_key_env) if args.signing_key_env else None
        error = None
        handoff = args.source_review is not None or (args.directory / "handoff.json").is_file()
        if handoff:
            from wannado.drl.deploy.handoff import verify_policy_handoff

            if args.baseline is not None or args.max_return_drop != 0:
                return _input_error(args, "Use --source-review to link a handoff to its acceptance package.")
            if not key:
                return _input_error(args, "Verify a handoff using --signing-key-env NAME with the trusted key.")
            verified = verify_policy_handoff(args.directory, signing_key=key, review_dir=args.source_review)
            if args.as_json:
                print(json.dumps(verified, allow_nan=False))
            else:
                print(f"Handoff: {'VALID' if verified['valid'] else 'INVALID'}")
                for reason in verified["errors"]:
                    print(f"  - {reason}")
            return 0 if verified["valid"] else 1
        if (args.require_signature or args.signing_key_env) and not key:
            error = "Supply --signing-key-env NAME and set that variable to the trusted verification key."
        elif args.baseline is None and args.max_return_drop != 0:
            error = "--max-return-drop requires a baseline package."
        if error:
            print(json.dumps({"error": error}) if args.as_json else error)
            return 2
        try:
            if args.baseline is not None:
                result = compare_acceptance_reports(args.directory, args.baseline, signing_key=key,
                                                    require_signature=args.require_signature,
                                                    max_return_drop=args.max_return_drop)
                ok = result["passed"]
            else:
                result = verify_acceptance_report(args.directory, signing_key=key, require_signature=args.require_signature)
                ok = result["valid"]
        except (OSError, ValueError, TypeError) as exc:
            print(json.dumps({"error": str(exc)}) if args.as_json else str(exc))
            return 2
        if args.as_json:
            print(json.dumps(result, indent=2, allow_nan=False))
        elif args.baseline is not None:
            print(f"Regression check: {'PASS' if ok else 'HOLD'}")
            for reason in result["reasons"]:
                print(f"  - {reason}")
        else:
            print(f"Package: {'VALID' if ok else 'INVALID'} · Signature: {result['signature_status']} · "
                  f"Recorded policy gate: {result['gate_passed']}")
            for reason in result["errors"]:
                print(f"  - {reason}")
        return 0 if ok else 1

    raise ValueError(f"Unknown acceptance command {args.command!r}.")
