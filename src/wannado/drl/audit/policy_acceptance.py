"""Paired rollout acceptance of one existing policy on a customer-owned simulator."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import runpy
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from wannado.drl.audit.action_contract import PolicyActionError
from wannado.drl.audit.external_adapter import _load_external_artifact, evaluate_external_policy
from wannado.drl.audit.policy_normalization import load_frozen_normalization
from wannado.drl.audit.policy_stress import stress_policy
from wannado.drl.audit.preflight import preflight_env
from wannado.drl.audit.rigor_auditor import audit_drl_rigor
from wannado.drl.core.checkpoint import PolicyBundle
from wannado.drl.core.types import EpisodeEvalStats, TrainResult
from wannado.drl.mdp.baselines import evaluate_heuristic_baseline, evaluate_random_baseline


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _BoundedSimulator:
    """Abort before an unbounded rollout can manufacture an episode return."""

    def __init__(self, env: Any, limit: int):
        self.env = env
        self.limit = limit
        self.steps = 0

    def __getattr__(self, key: str) -> Any:
        return getattr(self.env, key)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        self.steps = 0
        return self.env.reset(*args, **kwargs)

    def step(self, action: Any) -> Any:
        if self.steps >= self.limit:
            raise ValueError(
                f"Episode exceeded max_episode_steps={self.limit}. Check terminated/truncated signals "
                "or increase the explicit evaluation limit."
            )
        self.steps += 1
        return self.env.step(action)


def _environment_identity(
    factory: Any, heuristic: Any, interface: Path, files: Sequence[str]
) -> tuple[str, dict[str, dict[str, str]]]:
    """Bind implementations and explicitly declared simulator configuration/data files."""
    if isinstance(files, str) or not isinstance(files, (list, tuple)):
        raise TypeError("environment_files must be a list or tuple of simulator input paths.")
    evidence: dict[str, dict[str, str]] = {}
    for role, fn in (("factory", factory), ("heuristic", heuristic)):
        if fn is None:
            continue
        try:
            source = inspect.getsourcefile(fn)
        except TypeError:
            source = None
        if source and Path(source).is_file():
            evidence[role] = {"path": str(Path(source).resolve()), "sha256": _file_hash(Path(source))}
    for name in files:
        file = interface.parent / name
        evidence[f"asset:{name}"] = {"path": str(file.resolve()), "sha256": _file_hash(file)}
    hashes = {role: entry["sha256"] for role, entry in evidence.items()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(), evidence


@contextmanager
def _simulator(factory: Callable[[], Any], limit: int) -> Iterator[Any]:
    env = factory()
    try:
        if getattr(env, "num_envs", 1) != 1 or not all(callable(getattr(env, key, None)) for key in ("reset", "step")):
            raise ValueError(
                "make_env() must return one episodic simulator implementing reset(seed=...) and step(action)."
            )
        yield _BoundedSimulator(env, limit)
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()


def _finite_stats(stats: EpisodeEvalStats, episodes: int) -> bool:
    return (
        len(stats.returns) == len(stats.lengths) == episodes
        and all(length > 0 for length in stats.lengths)
        and all(
            math.isfinite(x)
            for x in (
                *stats.returns,
                stats.mean_return,
                *stats.task_metrics_mean.values(),
                *stats.reward_components_mean.values(),
            )
        )
        and (stats.mean_cost is None or math.isfinite(stats.mean_cost))
    )


def _json_finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run_policy_acceptance(
    interface_path: str | Path,
    *,
    policy_path: str | Path | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    episodes: int = 10,
    sb3_algo: str | None = None,
    max_episode_steps: int = 10000,
    normalization_path: str | Path | None = None,
    stress: bool = False,
    cost_limit: float | None = None,
) -> dict[str, Any]:
    """Evaluate one fixed policy against controls on disjoint, paired episode seeds.

    A trusted Python interface defines make_env(), plus make_policy() when a checkpoint
    is not supplied. A scaffolded load_env_interface() may provide the environment
    factory and heuristic. Factories must return fresh episodic simulators. No model
    is trained, and rollout seeds give no evidence about independent training runs.
    """
    seed_ids = list(seeds)
    if (
        len(seed_ids) < 3
        or any(type(seed) is not int or seed < 0 for seed in seed_ids)
        or len(set(seed_ids)) != len(seed_ids)
    ):
        raise ValueError("Provide at least three distinct nonnegative integer evaluation seeds.")
    if type(episodes) is not int or episodes < 1:
        raise ValueError("episodes must be a positive integer.")
    if type(max_episode_steps) is not int or max_episode_steps < 1:
        raise ValueError("max_episode_steps must be a positive integer.")
    if cost_limit is not None and (isinstance(cost_limit, bool) or not math.isfinite(cost_limit) or cost_limit < 0):
        raise ValueError("cost_limit must be finite and nonnegative.")
    if cost_limit is not None and not stress:
        raise ValueError("Use stress=True with a cost_limit to measure the per-episode cost budget.")
    path = Path(interface_path).resolve()
    interface_digest = _file_hash(path)
    with _customer_imports(path.parent):
        hooks = runpy.run_path(str(path))
        return _run_loaded(
            path,
            interface_digest,
            hooks,
            policy_path,
            seed_ids,
            episodes,
            sb3_algo,
            max_episode_steps,
            normalization_path,
            stress,
            cost_limit,
        )


_import_lock = threading.RLock()


@contextmanager
def _customer_imports(directory: Path) -> Iterator[None]:
    # Policy/env factories may import sibling modules lazily. Keep their directory
    # active until the last rollout and release customer modules loaded for this call.
    with _import_lock:
        before = set(sys.modules)
        sys.path.insert(0, str(directory))
        try:
            yield
        finally:
            sys.path.remove(str(directory))
            for name in set(sys.modules) - before:
                module_file = getattr(sys.modules.get(name), "__file__", None)
                if module_file:
                    origin = Path(module_file).resolve()
                    if origin.is_relative_to(directory):
                        root = origin.relative_to(directory).parts[0]
                        if root == name.split(".")[0] or root == f"{name}.py":
                            del sys.modules[name]


def _run_loaded(
    path: Path,
    interface_digest: str,
    hooks: dict[str, Any],
    policy_path: str | Path | None,
    seed_ids: list[int],
    episodes: int,
    sb3_algo: str | None,
    max_episode_steps: int,
    normalization_path: str | Path | None,
    stress: bool,
    cost_limit: float | None,
) -> dict[str, Any]:
    protocol = {
        "seeds": seed_ids,
        "episodes_per_seed": episodes,
        "scope": "fixed_policy_environment_evaluation",
        "episode_seed_rule": "seed * episodes_per_seed + episode_index",
        "max_episode_steps": max_episode_steps,
        "reward_unit": str(hooks.get("reward_unit", "environment_reward")),
        "stress_requested": stress,
        "raw_action_validation": "before_adapter_projection",
        "max_episode_cost": cost_limit,
    }
    if stress and hooks.get("simulation_only") is not True:
        reasons = []
        if hooks.get("simulation_only") is not True:
            reasons.append("stress_simulator_undeclared")

        return {
            "schema_version": "wannado.drl.policy_acceptance.v1",
            "passed": False,
            "stage": "stress_setup",
            "task": str(hooks.get("task_name", path.stem)),
            "interface": {"source": str(path), "sha256": interface_digest},
            "environment_inputs": {},
            "policy": {"source": str(policy_path or path), "sha256": None, "backend": None},
            "protocol": protocol,
            "preflight": {},
            "runs": [],
            "summary": {"seed_count": 0, "episodes_evaluated": 0, "seed_stats": {}},
            "stress": {
                "scope": "simulation_only",
                "hardware_tested": False,
                "passed": False,
                "thresholds": {"min_retention_ratio": 0.65, "max_episode_cost": cost_limit},
                "runs": [],
                "red_flags": reasons,
            },
            "red_flags": reasons,
            "recommendations": ["Declare simulation_only=True on an isolated simulator."],
        }
    iface = hooks["load_env_interface"]() if callable(hooks.get("load_env_interface")) else None
    factory = hooks.get("make_env", getattr(iface, "env_or_factory", None))
    if not callable(factory):
        raise TypeError(
            "Define make_env() returning a fresh Gym simulator, or supply a scaffolded EnvInterface factory."
        )
    heuristic = hooks.get("heuristic_fn", getattr(iface, "heuristic_fn", None))
    mdp_spec = hooks.get("mdp_spec", getattr(iface, "mdp_spec", None))
    if policy_path is not None:
        artifact = Path(policy_path).resolve()
        identity: dict[str, Any] = {"source": str(artifact), "sha256": _file_hash(artifact), "kind": "checkpoint"}
        policy = _load_external_artifact(artifact, sb3_algo=sb3_algo)
    else:
        if not callable(hooks.get("make_policy")):
            raise ValueError(
                "Define make_policy() to return the existing policy, or pass a PolicyBundle/SB3 checkpoint."
            )
        identity = {"source": f"{path}#make_policy", "sha256": interface_digest, "kind": "factory_source"}
        policy = hooks["make_policy"]()
    identity["backend"] = None
    identity["preprocessing"] = "policy_owned_or_unspecified"
    if isinstance(policy, PolicyBundle):
        identity["preprocessing"] = (
            "embedded_obs_rms" if policy.obs_rms is not None else "policy_bundle_raw_observation"
        )
    normalization = load_frozen_normalization(normalization_path) if normalization_path is not None else None
    if normalization_path is not None:
        if isinstance(policy, PolicyBundle):
            raise ValueError("PolicyBundle owns its preprocessing. Use its embedded obs_rms_state.")
        identity.update(
            preprocessing="explicit_frozen_vector", preprocessing_sha256=_file_hash(Path(normalization_path))
        )
    with _simulator(factory, max_episode_steps) as env:
        if normalization is not None:
            if getattr(env, "obs_rms", None) is not None:
                raise ValueError(
                    "The environment already exposes observation normalization; use a raw-observation environment."
                )
            if getattr(getattr(env, "observation_space", None), "shape", None) != normalization.mean.shape:
                raise ValueError(
                    f"Frozen normalization shape {normalization.mean.shape} does not match the environment."
                )

        env_heuristic = getattr(env, "heuristic_fn", None)
        env_has_heuristic = callable(env_heuristic)
        env_sha, env_inputs = _environment_identity(
            factory, heuristic or env_heuristic, path, hooks.get("environment_files", ())
        )
        pf = preflight_env(
            env,
            heuristic_fn=heuristic or getattr(env, "heuristic_fn", None),
            seed=seed_ids[0],
            baseline_episodes=episodes,
        )
    rows: list[dict[str, Any]] = []
    verdict: dict[str, Any] = {
        "schema_version": "wannado.drl.policy_acceptance.v1",
        "passed": False,
        "stage": "preflight",
        "task": str(hooks.get("task_name", getattr(iface, "task_name", path.stem))),
        "interface": {"source": str(path), "sha256": interface_digest},
        "environment_inputs": env_inputs,
        "policy": identity,
        "protocol": {
            **protocol,
            "heuristic_supplied": heuristic is not None or env_has_heuristic,
            "environment_sha256": env_sha,
        },
        "stress": None,
        "preflight": pf.to_dict(),
        "runs": rows,
        "summary": {"seed_count": 0, "episodes_evaluated": 0, "seed_stats": {}},
        "red_flags": [],
        "recommendations": list(pf.recommendations),
    }
    if not pf.ok:
        verdict["red_flags"] = ["preflight_failed", *pf.errors]
        return _json_finite(verdict)

    results: list[TrainResult] = []
    for seed in seed_ids:
        episode_start = seed * episodes
        with _simulator(factory, max_episode_steps) as env:
            random = evaluate_random_baseline(env, num_episodes=episodes, seed=episode_start)
        control = None
        if heuristic is not None or env_has_heuristic:
            with _simulator(factory, max_episode_steps) as env:
                control = evaluate_heuristic_baseline(
                    env, heuristic or getattr(env, "heuristic_fn", None), num_episodes=episodes, seed=episode_start
                )
        with _simulator(factory, max_episode_steps) as env:
            try:
                (result,) = evaluate_external_policy(
                    env,
                    policy,
                    eval_episodes=episodes,
                    eval_seed=episode_start,
                    vec_normalize=normalization,
                    strict_actions=True,
                )
            except PolicyActionError as exc:
                rows.append(
                    {
                        "seed": seed,
                        "episode_seed_start": episode_start,
                        "policy_mean_return": None,
                        "random_mean_return": random.mean_return,
                        "heuristic_mean_return": control.mean_return if control else None,
                        "policy_returns": [],
                        "random_returns": random.returns,
                        "heuristic_returns": control.returns if control else None,
                        "mean_cost": None,
                        "task_metrics": {},
                        "episodes": 0,
                        "passed": False,
                        "raw_actions_valid": False,
                        "red_flags": ["policy_action_contract_violation"],
                        "error": str(exc),
                    }
                )
                verdict["red_flags"].append("policy_action_contract_violation")
                verdict["recommendations"].append(f"Repair the policy output before the simulator step. {exc}")
                continue
        result.seed = seed
        stats = result.eval_stats
        if stats is None:
            raise ValueError("The external policy produced no episode measurements.")
        identity["backend"] = result.config["external_backend"]
        per_seed = audit_drl_rigor(
            [result], random_baseline=random, heuristic_baseline=control, mdp_spec=mdp_spec, min_seeds=1
        )
        issues = list(per_seed.red_flags)
        if not all(_finite_stats(s, episodes) for s in (stats, random, control) if s is not None):
            issues.append("incomplete_or_nonfinite_episode_evidence")
            verdict["recommendations"].append("Inspect per-step rewards, task metrics and costs for nonfinite values.")
        rows.append(
            {
                "seed": seed,
                "episode_seed_start": episode_start,
                "policy_mean_return": stats.mean_return,
                "random_mean_return": random.mean_return,
                "heuristic_mean_return": control.mean_return if control else None,
                "mean_cost": stats.mean_cost,
                "task_metrics": stats.task_metrics_mean,
                "episodes": len(stats.returns),
                "policy_returns": stats.returns,
                "random_returns": random.returns,
                "heuristic_returns": control.returns if control else None,
                "raw_actions_valid": True,
                "passed": not issues,
                "red_flags": issues,
            }
        )
        verdict["red_flags"].extend(issues)
        verdict["recommendations"].extend(per_seed.recommendations)
        results.append(result)
    # The paired per-seed audits above already checked the matching controls.
    aggregate = audit_drl_rigor(results, mdp_spec=mdp_spec, min_seeds=3)
    verdict["red_flags"] = list(dict.fromkeys([*verdict["red_flags"], *aggregate.red_flags]))
    verdict["recommendations"] = list(dict.fromkeys([*verdict["recommendations"], *aggregate.recommendations]))
    verdict["passed"] = not verdict["red_flags"]
    verdict["stage"] = "accepted" if verdict["passed"] else "policy_evaluation"
    verdict["summary"] = {
        "seed_count": len(results),
        "episodes_evaluated": sum(r["episodes"] for r in rows),
        "seed_stats": aggregate.seed_stats
        if len(results) == len(seed_ids) and aggregate.checks.get("all_seeds_evaluated")
        else {},
    }
    if stress and verdict["passed"]:
        evidence = stress_policy(
            lambda: _simulator(factory, max_episode_steps), policy, normalization, seed_ids, episodes, cost_limit
        )
        verdict["stress"] = evidence
        if not evidence["passed"]:
            verdict["passed"] = False
            verdict["stage"] = "simulation_stress"
            verdict["red_flags"].extend(evidence["red_flags"])
            verdict["recommendations"].append(
                "Inspect the failing seed and perturbation, step-level cost coverage and episode budget before handoff."
            )
    return _json_finite(verdict)
