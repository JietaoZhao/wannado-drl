"""Seed-paired disturbance evidence for a declared simulator and a frozen policy."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack
from dataclasses import asdict, dataclass, field
from numbers import Real
from typing import Any

from wannado.drl.audit.action_contract import PolicyActionError, check_raw_action
from wannado.drl.audit.external_adapter import wrap_external_policy
from wannado.drl.core.wrappers import UniversalGymAdapter
from wannado.drl.safety.sim2real import default_sim2real_perturbations, evaluate_sim2real_envelope


@dataclass
class CostCoverage:
    observed_steps: int = 0
    cost_steps: int = 0
    subtotal: float = 0.0
    episode_costs: list[float] = field(default_factory=list)

    def add(self, info: dict[str, Any], done: bool) -> None:
        self.observed_steps += 1
        value = info.get("cost")
        if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
            self.cost_steps += 1
            self.subtotal += float(value)
        if done:
            self.episode_costs.append(self.subtotal)
            self.subtotal = 0.0


class _MeasuredEnv(UniversalGymAdapter):
    """Count every applied step and validate actuator-delayed commands against current feasibility."""

    def __init__(self, raw: Any, *, structured_obs: bool):
        super().__init__(raw, structured_obs=structured_obs)
        self.coverage = CostCoverage()
        self.previous_info: dict[str, Any] = {}

    def reset(self, **kwargs: Any) -> Any:
        obs, self.previous_info = super().reset(**kwargs)
        return obs, self.previous_info

    def step(self, action: Any) -> Any:
        check_raw_action(self, action, self.previous_info)
        obs, reward, terminated, truncated, self.previous_info = super().step(action)
        self.coverage.add(self.previous_info, terminated or truncated)
        return obs, reward, terminated, truncated, self.previous_info


def stress_policy(
    env_context: Callable[[], AbstractContextManager[Any]],
    policy: Any,
    normalization: Any,
    seeds: list[int],
    episodes: int,
    cost_limit: float | None,
) -> dict[str, Any]:
    suite = default_sim2real_perturbations()
    threshold = 0.65
    flags: list[str] = []
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        start = seed * episodes
        seed_flags: list[str] = []
        scenarios: list[dict[str, Any]] = []
        with ExitStack() as stack:
            validation_env = stack.enter_context(env_context())
            wrapped = wrap_external_policy(policy, validation_env, vec_normalize=normalization, strict_actions=True)
            # A discrete action has no actuator gain or deadzone. Exclude the inapplicable test.
            profiles = [
                p
                for p in suite
                if p.name != "actuator_gain_and_deadzone" or wrapped.env_adapter.raw_action_kind == "continuous"
            ]
            measurements: list[_MeasuredEnv] = []

            def make_env(
                _structured: bool = wrapped.env_adapter.structured_obs, _measurements: list[_MeasuredEnv] = measurements
            ) -> _MeasuredEnv:
                raw = stack.enter_context(env_context())
                env = _MeasuredEnv(raw, structured_obs=_structured)
                _measurements.append(env)
                return env

            try:
                envelope = evaluate_sim2real_envelope(
                    make_env,
                    wrapped,
                    perturbations=profiles,
                    seed=start,
                    num_episodes=episodes,
                    min_retention_ratio=threshold,
                    cost_limit=cost_limit,
                )
                seed_flags.extend(envelope.red_flags)
                if not math.isfinite(envelope.cvar_retention_ratio) or envelope.cvar_retention_ratio < threshold:
                    seed_flags.append("stress_cvar_degradation")
                for result, env, profile in zip(envelope.scenarios, measurements, profiles, strict=True):
                    metrics = asdict(result)
                    coverage = env.coverage
                    complete = (
                        coverage.cost_steps == coverage.observed_steps
                        and coverage.observed_steps > 0
                        and len(coverage.episode_costs) == episodes
                    )
                    peak = max(coverage.episode_costs) if complete else None
                    if not complete:
                        if cost_limit is not None:
                            seed_flags.append("stress_cost_coverage_incomplete")
                        metrics["mean_cost"] = None
                    if cost_limit is not None and peak is not None and peak > cost_limit:
                        seed_flags.append("stress_episode_cost_exceeded")
                    if not all(
                        math.isfinite(metrics[name])
                        for name in ("mean_return", "std_return", "mean_length", "retention_ratio", "cvar_25")
                    ):
                        seed_flags.append("stress_nonfinite_measurement")
                    scenarios.append(
                        {
                            **metrics,
                            "max_episode_cost": peak,
                            "cost_steps": coverage.cost_steps,
                            "observed_steps": coverage.observed_steps,
                            "perturbation": asdict(profile),
                        }
                    )
            except PolicyActionError as exc:
                seed_flags.append("policy_action_contract_violation")
                scenarios.append({"name": "interrupted", "error": str(exc)})
        runs.append(
            {
                "seed": seed,
                "episode_seed_start": start,
                "scenarios": scenarios,
                "passed": not seed_flags,
                "red_flags": list(dict.fromkeys(seed_flags)),
            }
        )
        flags.extend(seed_flags)
    return {
        "scope": "simulation_only",
        "hardware_tested": False,
        "thresholds": {"min_retention_ratio": threshold, "max_episode_cost": cost_limit},
        "runs": runs,
        "red_flags": list(dict.fromkeys(flags)),
        "passed": not flags,
    }
