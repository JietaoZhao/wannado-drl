"""Deployment-time hard safety shields for discrete and continuous RL policies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from wannado.drl.core.obs_spec import ObsSpec, obs_to_tensor


@dataclass
class LinearConstraintSpec:
    """Polytope safety constraints ``A @ a <= b`` plus optional per-step slew-rate limits."""

    A: np.ndarray | None = None
    b: np.ndarray | None = None
    constraint_fn: Callable[[Any, dict[str, Any]], tuple[np.ndarray, np.ndarray]] | None = None
    max_action_delta: float | np.ndarray | None = None

    def resolve(self, obs: Any, info: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
        if self.constraint_fn is not None:
            a_dyn, b_dyn = self.constraint_fn(obs, info)
            return np.asarray(a_dyn, dtype=np.float64), np.asarray(b_dyn, dtype=np.float64).reshape(-1)
        a_arr = np.asarray(self.A, dtype=np.float64) if self.A is not None else None
        b_arr = np.asarray(self.b, dtype=np.float64).reshape(-1) if self.b is not None else None
        return a_arr, b_arr


def _unit_halfspaces(rows: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Normalize half-spaces for residuals in units of action-space distance."""
    if not np.isfinite(rows).all() or not np.isfinite(offsets).all():
        return None

    # Rescale before computing norms, so equivalent constraints with small coefficients survive.
    scale = np.max(np.abs(rows), axis=1)
    nonzero = scale > 0
    if np.any(offsets[~nonzero] < 0):
        return None
    rows = rows[nonzero] / scale[nonzero, None]
    norms = np.linalg.norm(rows, axis=1)
    rows = rows / norms[:, None]
    offsets = offsets[nonzero] / scale[nonzero] / norms
    return rows, offsets


def _max_polytope_violation(
    x: np.ndarray,
    low: np.ndarray | None,
    high: np.ndarray | None,
    a_mat: np.ndarray | None,
    b_vec: np.ndarray | None,
) -> float:
    if not np.all(np.isfinite(x)):
        return float("inf")
    viol = 0.0
    if low is not None:
        viol = max(viol, float(np.max(low - x)))
    if high is not None:
        viol = max(viol, float(np.max(x - high)))
    if a_mat is not None and b_vec is not None and a_mat.size > 0:
        a_2d = np.atleast_2d(a_mat)
        normalized = _unit_halfspaces(a_2d, b_vec)
        if normalized is None:
            return float("inf")
        rows, offsets = normalized
        viol = max(viol, float(np.max(rows @ x - offsets, initial=0.0)))
    return viol


def project_box_and_polytope(
    action: np.ndarray,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
    A: np.ndarray | None = None,
    b: np.ndarray | None = None,
    *,
    max_iters: int = 30,
    tol: float = 1e-6,
) -> tuple[np.ndarray, bool]:
    """Project continuous action onto intersection of box ``[low, high]`` and half-spaces ``A @ x <= b``.

    Uses Dykstra's alternating projection algorithm so convex intersections converge cleanly
    without external QP solver dependencies.
    """
    x = np.asarray(action, dtype=np.float64).reshape(-1).copy()
    if not x.size or max_iters < 1 or not np.isfinite(tol) or tol < 0:
        raise ValueError("Expected a nonempty action, positive iteration budget and finite tolerance.")
    lo = np.broadcast_to(-np.inf if low is None else low, x.shape)
    hi = np.broadcast_to(np.inf if high is None else high, x.shape)
    if (not np.isfinite(x).all() or np.isnan(lo).any() or np.isnan(hi).any()
            or np.any(lo > hi) or np.isposinf(lo).any() or np.isneginf(hi).any()):
        return x.astype(np.float32), False
    if (A is None) != (b is None):
        raise ValueError("Half-space matrix and offsets must be supplied together.")
    if A is None or (np.size(A) == 0 and np.size(b) == 0):
        clipped = np.clip(x, lo, hi).astype(np.float32)
        return clipped, _max_polytope_violation(clipped, lo, hi, None, None) <= tol

    rows = np.atleast_2d(np.asarray(A, dtype=np.float64))
    offsets = np.asarray(b, dtype=np.float64).reshape(-1)
    if rows.shape != (offsets.size, x.size):
        raise ValueError("Half-space dimensions must match the offsets and action.")
    normalized = _unit_halfspaces(rows, offsets)
    if normalized is None:
        return np.clip(x, lo, hi).astype(np.float32), False
    rows, offsets = normalized
    corrections = np.zeros(len(rows))
    box_correction = np.zeros_like(x)
    for _ in range(max_iters):
        for i, row in enumerate(rows):
            y = x + corrections[i] * row
            corrections[i] = max(0.0, float(row @ y - offsets[i]))
            x = y - corrections[i] * row
        y = x + box_correction
        x = np.clip(y, lo, hi)
        box_correction = y - x

        # Dykstra's dual corrections must be normals at the same feasible output.
        # Primal feasibility alone can stop on a non-nearest point.
        result = x.astype(np.float32)
        residual = rows @ result.astype(np.float64) - offsets
        if (np.all(residual <= tol)
                and np.all(np.minimum(corrections, np.abs(residual)) <= tol)
                and _max_polytope_violation(result, lo, hi, None, None) <= tol):
            return result, True
    return x.astype(np.float32), False


class CostCriticSafetyFilter:
    """Gradient-based continuous safety projection against a learned PyTorch Cost Critic ``Q_C(s, a)``."""

    def __init__(
        self,
        cost_critic: Any,
        *,
        step_cost_limit: float = 0.0,
        obs_rms: Any = None,
        obs_spec: ObsSpec | None = None,
        device: str | torch.device = "cpu",
        max_proj_steps: int = 4,
    ) -> None:
        self.cost_critic = cost_critic
        self.step_cost_limit = float(step_cost_limit)
        self.obs_rms = obs_rms
        self.obs_spec = obs_spec
        self.device = torch.device(device)
        self.max_proj_steps = max(1, int(max_proj_steps))

    def _eval_q_cost(self, obs_t: Any, act_t: torch.Tensor) -> torch.Tensor:
        out = self.cost_critic(obs_t, act_t)
        if isinstance(out, tuple):
            # Pessimistic upper bound across twin safety critics
            return torch.max(out[0], out[1]).reshape(())
        return out.reshape(())

    def _observation_tensor(self, obs: Any) -> Any:
        obs_proc = self.obs_rms.normalize(obs) if self.obs_rms is not None else obs
        if self.obs_spec is not None:
            obs_t: Any = obs_to_tensor(obs_proc, self.obs_spec, self.device, add_batch_dim=True)
        elif isinstance(obs_proc, dict):
            obs_t = {k: torch.as_tensor(v, dtype=torch.float32, device=self.device).unsqueeze(0) for k, v in obs_proc.items()}
        else:
            obs_t = torch.as_tensor(obs_proc, dtype=torch.float32, device=self.device).reshape(1, -1)
        return obs_t

    def violation(self, obs: Any, action: np.ndarray) -> float:
        with torch.no_grad():
            act = torch.as_tensor(action, dtype=torch.float32, device=self.device).reshape(1, -1)
            excess = float(self._eval_q_cost(self._observation_tensor(obs), act).item()) - self.step_cost_limit
        return max(0.0, excess) if np.isfinite(excess) else float("inf")

    @torch.inference_mode(False)
    @torch.enable_grad()
    def project(
        self, obs: Any, action: np.ndarray, *,
        low: np.ndarray | None = None, high: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        obs_t = self._observation_tensor(obs)
        act_np, box_ok = project_box_and_polytope(action, low, high)
        if not box_ok:
            return act_np, float("inf"), False
        a_cur = torch.as_tensor(act_np, dtype=torch.float32, device=self.device).unsqueeze(0)

        for _ in range(self.max_proj_steps):
            a_var = a_cur.detach().clone().requires_grad_(True)
            q_val = self._eval_q_cost(obs_t, a_var)
            excess = float(q_val.item()) - self.step_cost_limit
            if not np.isfinite(excess):
                return act_np, float("inf"), False
            if excess <= 1e-6:
                return a_var.detach().squeeze(0).cpu().numpy(), max(0.0, excess), True
            grad = torch.autograd.grad(q_val, a_var, allow_unused=True)[0] if q_val.requires_grad else None
            if grad is None or not torch.isfinite(grad).all():
                break
            grad_norm_sq = float(torch.sum(grad * grad).item())
            if grad_norm_sq <= 1e-12:
                break
            step_vec = (excess / (grad_norm_sq + 1e-8)) * grad.detach()
            a_next = a_var.detach() - step_vec
            a_next_np, _ = project_box_and_polytope(a_next.squeeze(0).cpu().numpy(), low=low, high=high)
            a_cur = torch.as_tensor(a_next_np, dtype=torch.float32, device=self.device).unsqueeze(0)

        out_np = a_cur.detach().squeeze(0).cpu().numpy().astype(np.float32)
        final_excess = self.violation(obs, out_np)
        return out_np, final_excess, final_excess <= 1e-3


class CBFActionFilter:
    """Discrete-time Control Barrier Function filter enforcing ``h(f(s, a)) >= (1 - alpha) * h(s)``."""

    def __init__(
        self,
        barrier_fn: Callable[[Any], float],
        next_state_fn: Callable[[Any, np.ndarray], Any],
        *,
        alpha_cbf: float = 0.5,
        fd_eps: float = 1e-3,
    ) -> None:
        self.barrier_fn = barrier_fn
        self.next_state_fn = next_state_fn
        self.alpha_cbf = float(alpha_cbf)
        self.fd_eps = float(fd_eps)

    def violation(self, obs: Any, action: np.ndarray) -> float:
        rhs = (1.0 - self.alpha_cbf) * float(self.barrier_fn(obs))
        gap = rhs - float(self.barrier_fn(self.next_state_fn(obs, action)))
        return max(0.0, gap) if np.isfinite(gap) else float("inf")

    def project(
        self,
        obs: Any,
        action: np.ndarray,
        *,
        low: np.ndarray | None = None,
        high: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        clipped, box_ok = project_box_and_polytope(action, low, high)
        if not box_ok:
            return clipped, float("inf"), False
        a_np = clipped.astype(np.float64)
        h_curr = float(self.barrier_fn(obs))
        rhs_min = (1.0 - self.alpha_cbf) * h_curr

        for _ in range(3):
            nxt = self.next_state_fn(obs, a_np.astype(np.float32))
            h_next = float(self.barrier_fn(nxt))
            violation = rhs_min - h_next
            if not np.isfinite(violation):
                return a_np.astype(np.float32), float("inf"), False
            if violation <= 1e-6:
                return a_np.astype(np.float32), 0.0, True

            grad = np.zeros_like(a_np)
            for j in range(a_np.shape[0]):
                a_pert = a_np.copy()
                a_pert[j] += self.fd_eps
                h_pert = float(self.barrier_fn(self.next_state_fn(obs, a_pert.astype(np.float32))))
                grad[j] = (h_pert - h_next) / self.fd_eps

            # Linearized constraint: grad^T (a - a_np) >= violation -> (-grad)^T a <= -grad^T a_np - violation
            a_proj, ok = project_box_and_polytope(
                a_np,
                low=low,
                high=high,
                A=(-grad).reshape(1, -1),
                b=np.array([-float(np.dot(grad, a_np)) - violation], dtype=np.float64),
            )
            a_np = np.asarray(a_proj, dtype=np.float64)
            if ok:
                post_viol = self.violation(obs, a_np.astype(np.float32))
                if post_viol <= 1e-5:
                    return a_np.astype(np.float32), post_viol, True

        post_viol = self.violation(obs, a_np.astype(np.float32))
        return a_np.astype(np.float32), post_viol, post_viol <= 1e-3


class RuntimeSafetyShield:
    """Wraps any base policy (PolicyBundle, SB3, nn.Module, callable) with hard runtime safety enforcement."""

    def __init__(
        self,
        base_policy: Any,
        *,
        linear_constraints: LinearConstraintSpec | None = None,
        cost_critic_filter: CostCriticSafetyFilter | None = None,
        cbf_filter: CBFActionFilter | None = None,
        safe_action_mask_fn: Callable[[Any, dict[str, Any]], np.ndarray] | None = None,
        action_low: np.ndarray | SequenceLike | None = None,
        action_high: np.ndarray | SequenceLike | None = None,
        fallback_policy_fn: Callable[[Any, dict[str, Any]], Any] | None = None,
    ) -> None:
        self.base_policy = base_policy
        self.linear_constraints = linear_constraints
        self.cost_critic_filter = cost_critic_filter
        self.cbf_filter = cbf_filter
        self.safe_action_mask_fn = safe_action_mask_fn
        self.action_low = np.asarray(action_low, dtype=np.float64).reshape(-1) if action_low is not None else None
        self.action_high = np.asarray(action_high, dtype=np.float64).reshape(-1) if action_high is not None else None
        self.fallback_policy_fn = fallback_policy_fn
        self.obs_spec = getattr(base_policy, "obs_spec", None)

        self._prev_action: np.ndarray | None = None
        self.total_steps = 0
        self.shield_interventions = 0
        self.fallback_count = 0
        self.max_projection_l2 = 0.0
        self.max_post_constraint_violation = 0.0

    def reset(self) -> None:
        self._prev_action = None
        hook = getattr(self.base_policy, "reset", None)
        if callable(hook):
            hook()

    def _call_base(self, obs: Any, info: dict[str, Any]) -> Any:
        if hasattr(self.base_policy, "predict") and callable(self.base_policy.predict):
            try:
                res = self.base_policy.predict(obs, deterministic=True)
                return res[0] if isinstance(res, tuple) and len(res) == 2 else res
            except TypeError:
                return self.base_policy.predict(obs)
        return self.base_policy(obs, info)

    def __call__(self, obs: Any, info: dict[str, Any] | None = None) -> Any:
        info_dict = dict(info or {})
        self.total_steps += 1
        raw_act = self._call_base(obs, info_dict)

        # Discrete action guarding
        if isinstance(raw_act, (int, np.integer)) or (np.ndim(raw_act) == 0 and np.issubdtype(np.asarray(raw_act).dtype, np.integer)):
            act_int = int(raw_act)
            mask_raw = (
                self.safe_action_mask_fn(obs, info_dict)
                if self.safe_action_mask_fn is not None
                else info_dict.get("action_mask")
            )
            if mask_raw is None:
                return act_int
            mask_bool = np.asarray(mask_raw, dtype=np.bool_).reshape(-1)
            if 0 <= act_int < mask_bool.size and bool(mask_bool[act_int]):
                return act_int
            self.shield_interventions += 1
            if self.fallback_policy_fn is not None:
                fb = int(self.fallback_policy_fn(obs, info_dict))
                if 0 <= fb < mask_bool.size and bool(mask_bool[fb]):
                    self.fallback_count += 1
                    return fb
            valid = np.flatnonzero(mask_bool)
            if valid.size > 0:
                self.fallback_count += 1
                return int(valid[0])
            self.max_post_constraint_violation = max(self.max_post_constraint_violation, 1.0)
            raise RuntimeError("Safety shield received an empty feasible action mask.")

        # Continuous action guarding (box bounds, slew-rate, linear polytope, Cost Critic, CBF)
        orig = np.asarray(raw_act, dtype=np.float32).reshape(-1).copy()
        safe = orig.copy()
        lo = self.action_low.copy() if self.action_low is not None else None
        hi = self.action_high.copy() if self.action_high is not None else None

        if self.linear_constraints is not None and self.linear_constraints.max_action_delta is not None and self._prev_action is not None:
            delta = np.asarray(self.linear_constraints.max_action_delta, dtype=np.float64)
            slew_lo = self._prev_action.astype(np.float64) - delta
            slew_hi = self._prev_action.astype(np.float64) + delta
            lo = slew_lo if lo is None else np.maximum(lo, slew_lo)
            hi = slew_hi if hi is None else np.minimum(hi, slew_hi)

        a_mat, b_vec = self.linear_constraints.resolve(obs, info_dict) if self.linear_constraints else (None, None)

        def final_violation(candidate: np.ndarray) -> tuple[float, bool]:
            linear = _max_polytope_violation(candidate.astype(np.float64), lo, hi, a_mat, b_vec)
            cost = self.cost_critic_filter.violation(obs, candidate) if self.cost_critic_filter else 0.0
            barrier = self.cbf_filter.violation(obs, candidate) if self.cbf_filter else 0.0
            return max(linear, cost, barrier), linear <= 1e-6 and max(cost, barrier) <= 1e-3

        safe, projected = project_box_and_polytope(safe, lo, hi, a_mat, b_vec)
        if projected and self.cost_critic_filter is not None:
            safe, _, _ = self.cost_critic_filter.project(obs, safe, low=lo, high=hi)
        if projected and self.cbf_filter is not None:
            safe, _, _ = self.cbf_filter.project(obs, safe, low=lo, high=hi)
        post_viol, feasible = final_violation(safe)
        if not (projected and feasible) and self.fallback_policy_fn is not None:
            fallback = np.asarray(self.fallback_policy_fn(obs, info_dict), dtype=np.float32).reshape(safe.shape)
            safe, projected = project_box_and_polytope(fallback, lo, hi, a_mat, b_vec)
            post_viol, feasible = final_violation(safe)
            self.fallback_count += 1
        if not (projected and feasible):
            self.shield_interventions += 1
            self.max_post_constraint_violation = max(self.max_post_constraint_violation, post_viol)
            raise RuntimeError("Safety shield could not certify an action under all configured constraints.")

        proj_l2 = float(np.linalg.norm(safe - orig))
        if proj_l2 > 1e-6:
            self.shield_interventions += 1
            self.max_projection_l2 = max(self.max_projection_l2, proj_l2)
        self.max_post_constraint_violation = max(self.max_post_constraint_violation, float(post_viol))
        self._prev_action = safe.copy()
        return safe

    def telemetry(self) -> dict[str, float | int]:
        rate = float(self.shield_interventions / max(1, self.total_steps))
        return {
            "total_steps": int(self.total_steps),
            "shield_interventions": int(self.shield_interventions),
            "intervention_rate": round(rate, 4),
            "fallback_count": int(self.fallback_count),
            "max_projection_l2": round(float(self.max_projection_l2), 6),
            "max_post_constraint_violation": round(float(self.max_post_constraint_violation), 6),
        }


SequenceLike = Any
