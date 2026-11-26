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


def _max_polytope_violation(
    x: np.ndarray,
    low: np.ndarray | None,
    high: np.ndarray | None,
    a_mat: np.ndarray | None,
    b_vec: np.ndarray | None,
) -> float:
    viol = 0.0
    if low is not None:
        fin_l = np.isfinite(low)
        if np.any(fin_l):
            viol = max(viol, float(np.max(np.maximum(0.0, low[fin_l] - x[fin_l]))))
    if high is not None:
        fin_h = np.isfinite(high)
        if np.any(fin_h):
            viol = max(viol, float(np.max(np.maximum(0.0, x[fin_h] - high[fin_h]))))
    if a_mat is not None and b_vec is not None and a_mat.size > 0:
        a_2d = np.atleast_2d(a_mat)
        viol = max(viol, float(np.max(np.maximum(0.0, a_2d @ x - b_vec))))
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
    lo = np.asarray(low, dtype=np.float64).reshape(-1) if low is not None else None
    hi = np.asarray(high, dtype=np.float64).reshape(-1) if high is not None else None

    if A is None or b is None or np.asarray(A).size == 0:
        if lo is not None:
            x = np.where(np.isfinite(lo), np.maximum(x, lo), x)
        if hi is not None:
            x = np.where(np.isfinite(hi), np.minimum(x, hi), x)
        return x.astype(np.float32), True

    a_mat = np.atleast_2d(np.asarray(A, dtype=np.float64))
    b_vec = np.asarray(b, dtype=np.float64).reshape(-1)
    m = a_mat.shape[0]
    row_norms_sq = np.sum(a_mat * a_mat, axis=1)

    # Increments for Dykstra's cyclic half-space + box projection (m half-spaces + 1 box)
    p_hs = np.zeros((m, x.shape[0]), dtype=np.float64)
    p_box = np.zeros_like(x)

    def _clip_box(vec: np.ndarray) -> np.ndarray:
        out = vec.copy()
        if lo is not None:
            out = np.where(np.isfinite(lo), np.maximum(out, lo), out)
        if hi is not None:
            out = np.where(np.isfinite(hi), np.minimum(out, hi), out)
        return out

    x = _clip_box(x)
    for _ in range(max(1, int(max_iters))):
        for i in range(m):
            denom = float(row_norms_sq[i])
            if denom <= 1e-12:
                continue
            y_i = x + p_hs[i]
            excess = float(np.dot(a_mat[i], y_i) - b_vec[i])
            if excess > 0.0:
                x_new = y_i - (excess / denom) * a_mat[i]
            else:
                x_new = y_i
            p_hs[i] = y_i - x_new
            x = x_new

        y_box = x + p_box
        x_box = _clip_box(y_box)
        p_box = y_box - x_box
        x = x_box

        if _max_polytope_violation(x, lo, hi, a_mat, b_vec) <= tol:
            return x.astype(np.float32), True

    # Final hard box clamp + feasibility check
    x = _clip_box(x)
    feasible = _max_polytope_violation(x, lo, hi, a_mat, b_vec) <= max(tol, 1e-4)
    return x.astype(np.float32), feasible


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

    def project(
        self,
        obs: Any,
        action: np.ndarray,
        *,
        low: np.ndarray | None = None,
        high: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        obs_proc = self.obs_rms.normalize(obs) if self.obs_rms is not None else obs
        if self.obs_spec is not None:
            obs_t: Any = obs_to_tensor(obs_proc, self.obs_spec, self.device, add_batch_dim=True)
        elif isinstance(obs_proc, dict):
            obs_t = {k: torch.as_tensor(v, dtype=torch.float32, device=self.device).unsqueeze(0) for k, v in obs_proc.items()}
        else:
            obs_t = torch.as_tensor(obs_proc, dtype=torch.float32, device=self.device).reshape(1, -1)

        act_np = np.asarray(action, dtype=np.float32).reshape(-1).copy()
        a_cur = torch.as_tensor(act_np, dtype=torch.float32, device=self.device).unsqueeze(0)

        for _ in range(self.max_proj_steps):
            a_var = a_cur.detach().clone().requires_grad_(True)
            q_val = self._eval_q_cost(obs_t, a_var)
            excess = float(q_val.item()) - self.step_cost_limit
            if excess <= 1e-6:
                return a_var.detach().squeeze(0).cpu().numpy(), max(0.0, excess), True
            grad = torch.autograd.grad(q_val, a_var)[0]
            grad_norm_sq = float(torch.sum(grad * grad).item())
            if grad_norm_sq <= 1e-12:
                break
            step_vec = (excess / (grad_norm_sq + 1e-8)) * grad.detach()
            a_next = a_var.detach() - step_vec
            a_next_np, _ = project_box_and_polytope(a_next.squeeze(0).cpu().numpy(), low=low, high=high)
            a_cur = torch.as_tensor(a_next_np, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            final_excess = max(0.0, float(self._eval_q_cost(obs_t, a_cur).item()) - self.step_cost_limit)
        out_np = a_cur.detach().squeeze(0).cpu().numpy().astype(np.float32)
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

    def project(
        self,
        obs: Any,
        action: np.ndarray,
        *,
        low: np.ndarray | None = None,
        high: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        a_np = np.asarray(action, dtype=np.float64).reshape(-1).copy()
        h_curr = float(self.barrier_fn(obs))
        rhs_min = (1.0 - self.alpha_cbf) * h_curr

        for _ in range(3):
            nxt = self.next_state_fn(obs, a_np.astype(np.float32))
            h_next = float(self.barrier_fn(nxt))
            violation = rhs_min - h_next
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
                nxt_after = self.next_state_fn(obs, a_np.astype(np.float32))
                post_viol = max(0.0, rhs_min - float(self.barrier_fn(nxt_after)))
                if post_viol <= 1e-5:
                    return a_np.astype(np.float32), post_viol, True

        nxt_fin = self.next_state_fn(obs, a_np.astype(np.float32))
        post_viol = max(0.0, rhs_min - float(self.barrier_fn(nxt_fin)))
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
            return act_int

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

        feasible = True
        post_viol = 0.0
        if self.linear_constraints is not None or lo is not None or hi is not None:
            a_mat, b_vec = self.linear_constraints.resolve(obs, info_dict) if self.linear_constraints is not None else (None, None)
            safe, poly_ok = project_box_and_polytope(safe, low=lo, high=hi, A=a_mat, b=b_vec)
            feasible = feasible and poly_ok
            post_viol = max(post_viol, _max_polytope_violation(safe.astype(np.float64), lo, hi, a_mat, b_vec))

        if self.cost_critic_filter is not None:
            safe, cost_v, cost_ok = self.cost_critic_filter.project(obs, safe, low=lo, high=hi)
            feasible = feasible and cost_ok
            post_viol = max(post_viol, cost_v)

        if self.cbf_filter is not None:
            safe, cbf_v, cbf_ok = self.cbf_filter.project(obs, safe, low=lo, high=hi)
            feasible = feasible and cbf_ok
            post_viol = max(post_viol, cbf_v)

        if not feasible and self.fallback_policy_fn is not None:
            fb_raw = np.asarray(self.fallback_policy_fn(obs, info_dict), dtype=np.float32).reshape(safe.shape)
            safe, _ = project_box_and_polytope(fb_raw, low=lo, high=hi)
            self.fallback_count += 1
            if self.linear_constraints is not None:
                a_mat, b_vec = self.linear_constraints.resolve(obs, info_dict)
                post_viol = _max_polytope_violation(safe.astype(np.float64), lo, hi, a_mat, b_vec)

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
