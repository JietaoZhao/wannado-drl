"""Sim-to-Real robustness stress-testing wrapper and degradation envelope suite."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np

from wannado.drl.core.offline_risk import compute_cvar
from wannado.drl.core.types import EpisodeEvalStats
from wannado.drl.core.wrappers import UniversalGymAdapter, ensure_gym_env
from wannado.drl.mdp.baselines import evaluate_policy_episodes


@dataclass(frozen=True)
class Sim2RealPerturbation:
    """Configurable hardware deployment disturbance profile for RL policy validation."""

    name: str
    obs_delay_steps: int = 0
    action_delay_steps: int = 0
    obs_noise_std: float = 0.0
    obs_dropout_prob: float = 0.0
    action_gain_scale: float = 1.0
    action_deadzone: float = 0.0
    max_action_slew: float | None = None
    reset_options: dict[str, Any] | None = None


def default_sim2real_perturbations() -> list[Sim2RealPerturbation]:
    """Return the standard 5-scenario Sim-to-Real stress envelope."""
    return [
        Sim2RealPerturbation(name="nominal"),
        Sim2RealPerturbation(name="latency_1step", obs_delay_steps=1, action_delay_steps=0),
        Sim2RealPerturbation(name="latency_2step", obs_delay_steps=1, action_delay_steps=1),
        Sim2RealPerturbation(name="sensor_noise_and_dropout", obs_noise_std=0.05, obs_dropout_prob=0.10),
        Sim2RealPerturbation(name="actuator_gain_and_deadzone", action_gain_scale=0.85, action_deadzone=0.05),
    ]


class Sim2RealWrapper(gym.Wrapper):
    """Applies sensor/actuator latency, noise, packet dropout, gain drift, and slew bounds cleanly."""

    def __init__(self, env: gym.Env[Any, Any], perturbation: Sim2RealPerturbation, *, seed: int = 42) -> None:
        super().__init__(env)
        self.perturbation = perturbation
        self._rng = np.random.default_rng(seed)
        self._obs_queue: deque[Any] = deque()
        self._act_queue: deque[Any] = deque()
        self._last_obs: Any = None
        self._prev_applied_action: Any = None
        self._is_discrete = hasattr(env.action_space, "n") and not hasattr(env.action_space, "nvec")

    def _zero_action(self) -> Any:
        if self._is_discrete:
            return 0
        if hasattr(self.env.action_space, "nvec"):
            return np.zeros_like(np.asarray(self.env.action_space.nvec, dtype=np.int64))
        shape = getattr(self.env.action_space, "shape", (1,))
        return np.zeros(shape, dtype=np.float32)

    def _copy_obs(self, obs: Any) -> Any:
        if isinstance(obs, dict):
            return {k: self._copy_obs(v) for k, v in obs.items()}
        if isinstance(obs, tuple):
            return tuple(self._copy_obs(v) for v in obs)
        return np.asarray(obs).copy()

    def _disturb_obs(self, obs: Any) -> Any:
        p = self.perturbation
        if p.obs_dropout_prob > 0.0 and self._last_obs is not None and float(self._rng.random()) < p.obs_dropout_prob:
            return self._copy_obs(self._last_obs)
        out = self._copy_obs(obs)
        if p.obs_noise_std > 0.0:
            def add_noise(value: Any, space: gym.Space) -> Any:
                if isinstance(space, gym.spaces.Dict):
                    return {k: add_noise(value[k], sub) for k, sub in space.spaces.items()}
                if isinstance(space, gym.spaces.Tuple):
                    return tuple(add_noise(v, sub) for v, sub in zip(value, space.spaces))
                if isinstance(space, gym.spaces.Box) and np.issubdtype(space.dtype, np.floating):
                    noisy = value + self._rng.normal(0.0, p.obs_noise_std, size=np.shape(value))
                    return np.clip(noisy, space.low, space.high).astype(space.dtype)
                return value

            out = add_noise(out, self.observation_space)
        self._last_obs = self._copy_obs(out)
        return out

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        merged_opts = dict(options or {})
        if self.perturbation.reset_options:
            merged_opts.update(self.perturbation.reset_options)
        if merged_opts:
            try:
                out = self.env.reset(seed=seed, options=merged_opts)
            except TypeError:
                out = self.env.reset(seed=seed)
        else:
            out = self.env.reset(seed=seed)
        obs, info = out if isinstance(out, tuple) and len(out) == 2 else (out, {})

        self._last_obs = self._copy_obs(obs)
        self._prev_applied_action = None
        self._obs_queue.clear()
        for _ in range(max(0, int(self.perturbation.obs_delay_steps))):
            self._obs_queue.append(self._copy_obs(obs))
        self._act_queue.clear()
        for _ in range(max(0, int(self.perturbation.action_delay_steps))):
            self._act_queue.append(self._zero_action())
        return self._disturb_obs(obs), dict(info)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        p = self.perturbation
        act_to_queue = action
        if p.action_delay_steps > 0:
            self._act_queue.append(action)
            act_to_apply = self._act_queue.popleft()
        else:
            act_to_apply = act_to_queue

        if not self._is_discrete and not hasattr(self.env.action_space, "nvec"):
            arr = np.asarray(act_to_apply, dtype=np.float32) * float(p.action_gain_scale)
            if p.action_deadzone > 0.0:
                arr = np.where(np.abs(arr) < float(p.action_deadzone), 0.0, arr)
            if p.max_action_slew is not None and self._prev_applied_action is not None:
                prev = np.asarray(self._prev_applied_action, dtype=np.float32)
                arr = np.clip(arr, prev - float(p.max_action_slew), prev + float(p.max_action_slew))
            low = getattr(self.env.action_space, "low", None)
            high = getattr(self.env.action_space, "high", None)
            if low is not None and high is not None:
                arr = np.clip(arr, low, high)
            self._prev_applied_action = arr.copy()
            act_exec: Any = arr.astype(np.float32)
        else:
            act_exec = act_to_apply

        out = self.env.step(act_exec)
        if len(out) == 5:
            obs, rew, term, trunc, info = out
        elif len(out) == 4:
            obs, rew, done, info = out
            trunc = bool(info.get("TimeLimit.truncated", False)) if isinstance(info, dict) else False
            term = bool(done) and not trunc
        else:
            raise ValueError(f"Unsupported wrapped env.step() tuple length: {len(out)}")

        obs_clean = self._copy_obs(obs)
        if p.obs_delay_steps > 0:
            self._obs_queue.append(obs_clean)
            obs_delayed = self._obs_queue.popleft()
        else:
            obs_delayed = obs_clean

        return self._disturb_obs(obs_delayed), float(rew), bool(term), bool(trunc), dict(info) if isinstance(info, dict) else {}


@dataclass
class Sim2RealScenarioResult:
    name: str
    mean_return: float
    std_return: float
    cvar_25: float
    mean_length: float
    mean_cost: float | None = None
    retention_ratio: float = 1.0


@dataclass
class Sim2RealEnvelopeReport:
    """Summary of policy robustness across nominal & hardware-disturbed Sim-to-Real scenarios."""

    passed: bool
    nominal_mean_return: float
    worst_case_return: float
    worst_case_scenario: str
    worst_case_retention_ratio: float
    cvar_retention_ratio: float
    max_scenario_cost: float | None = None
    scenarios: list[Sim2RealScenarioResult] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "nominal_mean_return": round(float(self.nominal_mean_return), 4),
            "worst_case_return": round(float(self.worst_case_return), 4),
            "worst_case_scenario": self.worst_case_scenario,
            "worst_case_retention_ratio": round(float(self.worst_case_retention_ratio), 4),
            "cvar_retention_ratio": round(float(self.cvar_retention_ratio), 4),
            "max_scenario_cost": round(float(self.max_scenario_cost), 4) if self.max_scenario_cost is not None else None,
            "scenarios": [asdict(s) for s in self.scenarios],
            "red_flags": list(self.red_flags),
        }

    def format_report(self) -> str:
        tag = "PASS" if self.passed else "FAIL"
        lines = [
            f"[wannado.drl Sim-to-Real Envelope: {tag}]",
            f"  Nominal Mean={self.nominal_mean_return:.2f} | Worst={self.worst_case_return:.2f} ({self.worst_case_scenario}, retention={self.worst_case_retention_ratio:.1%})",
        ]
        for s in self.scenarios:
            cost_s = f", cost={s.mean_cost:.2f}" if s.mean_cost is not None else ""
            lines.append(f"    - {s.name:<28s}: return={s.mean_return:.2f} ± {s.std_return:.2f}, cvar25={s.cvar_25:.2f}{cost_s} (ret={s.retention_ratio:.1%})")
        if self.red_flags:
            lines.append("  Red Flags: " + ", ".join(self.red_flags))
        return "\n".join(lines)


def _retention_ratio(nominal: float, perturbed: float) -> float:
    if nominal > 1e-6:
        return float(perturbed / nominal)
    if nominal < -1e-6:
        # Higher return is better; e.g. nominal=-100 dropping to -200 => ratio=0.50
        return float(nominal / perturbed) if perturbed < nominal else 1.0
    return 1.0 if perturbed >= -1e-6 else 0.0


def evaluate_sim2real_envelope(
    env_or_factory: Any,
    policy_fn: Any,
    *,
    perturbations: list[Sim2RealPerturbation] | None = None,
    num_episodes: int = 8,
    seed: int = 2000,
    min_retention_ratio: float = 0.65,
    cost_limit: float | None = None,
) -> Sim2RealEnvelopeReport:
    """Evaluate a trained or external policy under standardized latency/noise/gain Sim-to-Real disturbances."""
    suite = perturbations if perturbations is not None else default_sim2real_perturbations()
    if not suite:
        raise ValueError("perturbations list cannot be empty.")

    if num_episodes < 1 or not np.isfinite(min_retention_ratio) or (cost_limit is not None and not np.isfinite(cost_limit)):
        raise ValueError("Expected positive episode count and finite envelope thresholds.")
    policy_spec = getattr(policy_fn, "obs_spec", None)
    needs_structured = bool(policy_spec is not None and getattr(policy_spec, "kind", "vector") != "vector")

    raw_stats: list[tuple[Sim2RealPerturbation, EpisodeEvalStats]] = []
    for pert in suite:
        def _make_perturbed_env(_pert: Sim2RealPerturbation = pert) -> Sim2RealWrapper:
            base: UniversalGymAdapter = ensure_gym_env(env_or_factory, structured_obs=needs_structured)
            return Sim2RealWrapper(base, _pert, seed=seed)

        est = evaluate_policy_episodes(_make_perturbed_env, policy_fn, num_episodes=num_episodes, seed=seed)
        raw_stats.append((pert, est))

    nom_pert, nom_est = raw_stats[0]
    nom_mean = float(nom_est.mean_return)
    nom_cvar = float(compute_cvar(nom_est.returns, alpha=0.25))

    scenarios: list[Sim2RealScenarioResult] = []
    cost_vals: list[float] = []
    cvar_retentions: list[float] = []
    for pert, est in raw_stats:
        cvar_v = float(compute_cvar(est.returns, alpha=0.25))
        ret_ratio = _retention_ratio(nom_mean, float(est.mean_return)) if pert is not nom_pert else 1.0
        cvar_retentions.append(_retention_ratio(nom_cvar, cvar_v) if pert is not nom_pert else 1.0)
        if est.mean_cost is not None:
            cost_vals.append(float(est.mean_cost))
        scenarios.append(
            Sim2RealScenarioResult(
                name=pert.name,
                mean_return=float(est.mean_return),
                std_return=float(est.std_return),
                cvar_25=cvar_v,
                mean_length=float(est.mean_length),
                mean_cost=est.mean_cost,
                retention_ratio=ret_ratio,
            )
        )

    worst_scen = min(scenarios, key=lambda s: s.mean_return)
    worst_retention = min(s.retention_ratio for s in scenarios)
    min_cvar_retention = min(cvar_retentions) if cvar_retentions else 1.0
    max_cost = max(cost_vals) if cost_vals else None

    red_flags: list[str] = []
    if worst_retention < float(min_retention_ratio):
        red_flags.append("sim2real_degradation_exceeds_threshold")
    if any(not np.isfinite(v) for v in cost_vals):
        red_flags.append("sim2real_nonfinite_cost")
    if cost_limit is not None and len(cost_vals) != len(scenarios):
        red_flags.append("sim2real_missing_scenario_cost")
    if cost_limit is not None and max_cost is not None and max_cost > float(cost_limit):
        red_flags.append("sim2real_safety_cost_breach")

    return Sim2RealEnvelopeReport(
        passed=len(red_flags) == 0,
        nominal_mean_return=nom_mean,
        worst_case_return=worst_scen.mean_return,
        worst_case_scenario=worst_scen.name,
        worst_case_retention_ratio=worst_retention,
        cvar_retention_ratio=min_cvar_retention,
        max_scenario_cost=max_cost,
        scenarios=scenarios,
        red_flags=red_flags,
    )
