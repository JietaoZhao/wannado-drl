"""Batched Offline Policy Evaluation (Propensity MLE, WIS, FQE, Doubly Robust WDR, HCOPE LCB), OOD audit & risk tools."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from wannado.drl.core.networks import QNetwork, TwinQCritic, build_feature_extractor, build_mlp, mask_action_scores
from wannado.drl.core.obs_spec import obs_to_tensor, slice_obs
from wannado.drl.core.utils import (
    hard_update,
    polyak_update,
    resolve_device,
    set_global_seed,
    validate_bootstrap_options,
)
from wannado.drl.core.wrappers import DictRunningMeanStd, OfflineTransitionDataset


def compute_cvar(returns: Sequence[float] | np.ndarray, *, alpha: float = 0.05) -> float:
    """Compute lower-tail Conditional Value-at-Risk (Expected Shortfall at level ``alpha``).

    Returns the mean of the worst ``alpha`` fraction of returns (higher is better; matches
    Acerbi & Tasche 2002 coherent risk ordering on reward distributions).
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}.")
    arr = np.asarray(returns, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    sorted_vals = np.sort(arr)
    tail_mass = float(alpha) * sorted_vals.size
    count = int(tail_mass)
    total = float(np.sum(sorted_vals[:count]))
    if count < sorted_vals.size:
        total += (tail_mass - count) * float(sorted_vals[count])
    return total / tail_mass


def compute_sharpe_and_drawdown(
    returns: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute return, volatility, Sharpe-like ratio, maximum drawdown, VaR, and CVaR."""
    arr = np.asarray(returns, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "mean_return": 0.0,
            "std_return": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "var_alpha": 0.0,
            "cvar_alpha": 0.0,
        }
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=0))
    sharpe = float(mean_r / max(std_r, 1e-8))
    cum = np.cumsum(arr)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    drawdowns = np.maximum(0.0, peaks - cum)
    max_dd = float(np.max(drawdowns)) if drawdowns.size else 0.0
    q_val = float(np.quantile(arr, alpha))
    return {
        "mean_return": mean_r,
        "std_return": std_r,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "var_alpha": q_val,
        "cvar_alpha": compute_cvar(arr, alpha=alpha),
    }


def apply_simplex_projection(
    weights: np.ndarray | Sequence[float],
    *,
    min_weight: float = 0.0,
    use_softmax: bool = False,
    temperature: float = 1.0,
) -> np.ndarray:
    """Project raw actor outputs onto the probability simplex (``w >= min_weight``, ``sum(w) == 1``).

    Uses Duchi et al. (2008) exact Euclidean simplex projection by default, or temperature-scaled
    softmax normalization when ``use_softmax=True``.
    """
    v = np.asarray(weights, dtype=np.float64).reshape(-1)
    n = int(v.size)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    v = np.nan_to_num(v, nan=0.0, posinf=1.0, neginf=-1.0)
    floor = float(min_weight)
    if floor < 0.0 or floor * n > 1.0 + 1e-8:
        raise ValueError(f"Infeasible simplex min_weight={min_weight} for {n} assets.")
    residual = max(0.0, 1.0 - floor * n)
    if use_softmax:
        scaled = (v - np.max(v)) / max(float(temperature), 1e-6)
        exp_v = np.exp(np.clip(scaled, -40.0, 40.0))
        probs = exp_v / max(float(np.sum(exp_v)), 1e-12)
        return (floor + residual * probs).astype(np.float32)

    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - residual
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.flatnonzero(cond)[-1]) if np.any(cond) else 0
    theta = cssv[rho] / float(rho + 1)
    proj = np.maximum(v - theta, 0.0) + floor
    s = float(np.sum(proj))
    if s > 0.0:
        proj = proj / s
    return proj.astype(np.float32)


class PortfolioSimplexWrapper(gym.Wrapper):
    """Wrap any continuous allocation env so policy actions always lie on the portfolio simplex.

    Maps raw continuous vectors onto non-negative weights summing to 1.0, appends turnover &
    concentration metrics into ``info['task_metrics']``, and optionally deducts proportional
    transaction costs from step rewards.
    """

    def __init__(
        self,
        env: gym.Env[Any, Any],
        *,
        use_softmax: bool = False,
        min_weight: float = 0.0,
        turnover_cost: float = 0.0,
    ) -> None:
        super().__init__(env)
        self.use_softmax = bool(use_softmax)
        self.min_weight = float(min_weight)
        self.turnover_cost = float(turnover_cost)
        self._prev_weights: np.ndarray | None = None

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        out = self.env.reset(**kwargs)
        obs, info = out if isinstance(out, tuple) and len(out) == 2 else (out, {})
        self._prev_weights = None
        return obs, dict(info)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        w = apply_simplex_projection(action, min_weight=self.min_weight, use_softmax=self.use_softmax)
        turnover = float(np.sum(np.abs(w - self._prev_weights))) if self._prev_weights is not None else 0.0
        self._prev_weights = w.copy()

        out = self.env.step(w)
        if len(out) == 5:
            obs, rew, term, trunc, raw_info = out
            info = dict(raw_info) if isinstance(raw_info, dict) else {}
        elif len(out) == 4:
            obs, rew, done, raw_info = out
            info = dict(raw_info) if isinstance(raw_info, dict) else {}
            trunc = bool(info.get("TimeLimit.truncated", False))
            term = bool(done) and not trunc
        else:
            raise ValueError(f"Unsupported wrapped env.step() tuple length: {len(out)}")

        adj_rew = float(rew) - self.turnover_cost * turnover
        t_metrics = dict(info.get("task_metrics") or {})
        t_metrics["portfolio_turnover"] = turnover
        t_metrics["max_asset_weight"] = float(np.max(w)) if w.size else 0.0
        t_metrics["herfindahl_concentration"] = float(np.sum(w * w)) if w.size else 0.0
        info["task_metrics"] = t_metrics
        info["simplex_weights"] = w
        return obs, adj_rew, bool(term), bool(trunc), info


def _split_dataset_episodes(dataset: OfflineTransitionDataset) -> list[np.ndarray]:
    n = len(dataset)
    if n == 0:
        return []
    ends = np.asarray(dataset.terminateds, dtype=bool).reshape(n).copy()
    if "truncateds" in dataset.extra:
        ends |= np.asarray(dataset.extra["truncateds"], dtype=bool).reshape(n)
    if "episode_ids" in dataset.extra:
        ids = np.asarray(dataset.extra["episode_ids"]).reshape(n)
        ends[:-1] |= ids[:-1] != ids[1:]
    return list(np.split(np.arange(n, dtype=np.int64), np.flatnonzero(ends[:-1]) + 1))


def _predict_actions_batched(
    policy_fn: Any,
    obs: Any,
    masks: np.ndarray | None,
    dataset: OfflineTransitionDataset,
) -> np.ndarray:
    """Fast vectorized policy prediction when ``policy_fn.predict_batch`` is available, with safe fallback."""
    n = len(obs[next(iter(obs))]) if isinstance(obs, dict) else int(np.asarray(obs).shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int64 if dataset.is_discrete else np.float32)
    batch_fn = getattr(policy_fn, "predict_batch", None)
    if callable(batch_fn):
        arr = np.asarray(batch_fn(obs, action_masks=masks, deterministic=True))
        return arr.astype(np.int64).reshape(n) if dataset.is_discrete else arr.astype(np.float32).reshape(n, dataset.action_dim)

    if dataset.is_discrete:
        out_d = np.empty(n, dtype=np.int64)
        for i in range(n):
            info_i = {"action_mask": masks[i]} if masks is not None else {}
            out_d[i] = int(np.asarray(policy_fn(slice_obs(obs, i), info_i)).item())
        return out_d

    out_c = np.empty((n, dataset.action_dim), dtype=np.float32)
    for i in range(n):
        out_c[i] = np.asarray(policy_fn(slice_obs(obs, i), {}), dtype=np.float32).reshape(dataset.action_dim)
    return out_c


class _ContinuousBehaviorNet(nn.Module):
    def __init__(self, obs_spec: Any, action_dim: int, hidden_dims: tuple[int, ...]) -> None:
        super().__init__()
        self.extractor, feat_dim = build_feature_extractor(obs_spec, extractor_type="auto")
        self.mean_net = build_mlp(feat_dim, hidden_dims, action_dim, activation=nn.ReLU)
        self.log_std = nn.Parameter(torch.zeros(1, action_dim))

    def forward(self, obs_t: Any) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.extractor(obs_t)
        return self.mean_net(feat), self.log_std.clamp(-4.0, 2.0).expand(feat.shape[0], -1)


@dataclass
class BehaviorPropensityResult:
    """Fitted behavior policy propensity model ``hat_pi_beta(a | s)`` and OOD audit scorer."""

    is_discrete: bool
    action_dim: int
    behavior_probs: np.ndarray
    pred_means_or_probs: np.ndarray
    pred_stds: np.ndarray | None
    logged_actions: np.ndarray

    def score_policy_ood(self, policy_actions: np.ndarray) -> dict[str, float]:
        """Measure distribution shift & OOD extrapolation gap between ``policy_actions`` and behavior data."""
        if self.logged_actions.shape[0] == 0:
            return {"ood_action_gap": 0.0, "ood_zscore": 0.0, "action_agreement_rate": 1.0, "mean_target_behavior_prob": 1.0}

        if self.is_discrete:
            p_act = np.asarray(policy_actions, dtype=np.int64).reshape(-1)
            probs_mat = self.pred_means_or_probs  # (N, A)
            target_probs = np.clip(probs_mat[np.arange(p_act.shape[0]), np.clip(p_act, 0, self.action_dim - 1)], 1e-4, 1.0)
            agree = float(np.mean(p_act == self.logged_actions.astype(np.int64).reshape(-1)))
            mean_tp = float(np.mean(target_probs))
            ood_gap = float(np.mean(1.0 - target_probs))
            # Convert low behavior support probability into equivalent z-score
            min_prob_z = float(np.mean(np.sqrt(np.maximum(0.0, -2.0 * np.log(np.clip(target_probs, 1e-4, 1.0))))))
            return {
                "ood_action_gap": round(ood_gap, 4),
                "ood_zscore": round(min_prob_z, 4),
                "action_agreement_rate": round(agree, 4),
                "mean_target_behavior_prob": round(mean_tp, 4),
            }

        p_act_c = np.asarray(policy_actions, dtype=np.float64).reshape(-1, self.action_dim)
        mu = self.pred_means_or_probs.astype(np.float64)
        std = np.maximum(self.pred_stds if self.pred_stds is not None else np.ones_like(mu), 0.1)
        z_dists = np.sqrt(np.mean(((p_act_c - mu) / std) ** 2, axis=-1))
        data_span = np.maximum(np.std(self.logged_actions.astype(np.float64), axis=0), 0.1)
        raw_gap = np.sqrt(np.mean(((p_act_c - self.logged_actions.astype(np.float64)) / data_span) ** 2, axis=-1))
        agree_c = float(np.mean(z_dists < 1.0))
        return {
            "ood_action_gap": round(float(np.mean(raw_gap)), 4),
            "ood_zscore": round(float(np.mean(z_dists)), 4),
            "action_agreement_rate": round(agree_c, 4),
            "mean_target_behavior_prob": round(float(np.mean(np.exp(-0.5 * z_dists**2))), 4),
        }


def _gaussian_log_density(actions: np.ndarray, means: np.ndarray, std: np.ndarray) -> np.ndarray:
    # A diagonal multivariate Gaussian is a product over action dimensions.
    return -0.5 * np.sum(((actions - means) / std) ** 2 + 2 * np.log(std) + np.log(2 * np.pi), axis=-1)


def fit_behavior_propensity(
    dataset: OfflineTransitionDataset,
    *,
    hidden_dims: tuple[int, ...] = (64, 64),
    num_steps: int = 100,
    lr: float = 1e-3,
    batch_size: int = 128,
    seed: int = 42,
    device: str = "auto",
) -> BehaviorPropensityResult:
    """Fit parametric behavior policy ``hat_pi_beta(a | s)`` over ``OfflineTransitionDataset`` for WDR & OOD auditing."""
    n = len(dataset)
    if n == 0:
        raise ValueError("Fitting behavior propensity requires at least one transition.")

    rng = set_global_seed(seed)
    dev = resolve_device(device)
    obs_spec = dataset.resolved_obs_spec
    obs_rms = DictRunningMeanStd(obs_spec)
    obs_rms.update(dataset.obs)
    obs_rms.freeze(True)
    obs_norm = obs_rms.normalize(dataset.obs)
    bs = min(batch_size, n)

    if dataset.is_discrete:
        net: Any = QNetwork(obs_spec, dataset.action_dim, hidden_dims=hidden_dims).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        acts_all = dataset.actions.astype(np.int64).reshape(-1)
        masks_raw = dataset.extra.get("action_masks")
        masks_all = np.asarray(masks_raw, dtype=np.bool_) if masks_raw is not None else None

        for _ in range(max(1, int(num_steps))):
            idx = rng.integers(0, n, size=bs)
            bo = obs_to_tensor(slice_obs(obs_norm, idx), obs_spec, dev, add_batch_dim=False)
            ba = torch.as_tensor(acts_all[idx], device=dev, dtype=torch.long)
            logits = net(bo)
            if masks_all is not None:
                bm = torch.as_tensor(masks_all[idx], device=dev, dtype=torch.bool)
                has_v = bm.any(dim=1, keepdim=True)
                bm = torch.where(has_v, bm, torch.ones_like(bm))
                logits = mask_action_scores(logits, bm)
            loss = F.cross_entropy(logits, ba)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()

        with torch.no_grad():
            full_o = obs_to_tensor(obs_norm, obs_spec, dev, add_batch_dim=False)
            full_logits = net(full_o)
            if masks_all is not None:
                fm = torch.as_tensor(masks_all, device=dev, dtype=torch.bool)
                has_v = fm.any(dim=1, keepdim=True)
                fm = torch.where(has_v, fm, torch.ones_like(fm))
                full_logits = mask_action_scores(full_logits, fm)
            probs_mat = F.softmax(full_logits, dim=-1).cpu().numpy().astype(np.float64)
            beh_probs = np.clip(probs_mat[np.arange(n), np.clip(acts_all, 0, dataset.action_dim - 1)], 1e-4, 1.0)
        return BehaviorPropensityResult(
            is_discrete=True,
            action_dim=dataset.action_dim,
            behavior_probs=beh_probs,
            pred_means_or_probs=probs_mat,
            pred_stds=None,
            logged_actions=acts_all,
        )

    c_net = _ContinuousBehaviorNet(obs_spec, dataset.action_dim, hidden_dims=hidden_dims).to(dev)
    c_opt = torch.optim.Adam(c_net.parameters(), lr=lr)
    acts_c = dataset.actions.astype(np.float32).reshape(n, dataset.action_dim)

    for _ in range(max(1, int(num_steps))):
        idx = rng.integers(0, n, size=bs)
        bo = obs_to_tensor(slice_obs(obs_norm, idx), obs_spec, dev, add_batch_dim=False)
        ba_c = torch.as_tensor(acts_c[idx], device=dev, dtype=torch.float32)
        mu, log_std = c_net(bo)
        std = torch.exp(log_std)
        nll = 0.5 * (((ba_c - mu) / std) ** 2 + 2.0 * log_std).mean()
        c_opt.zero_grad()
        nll.backward()
        torch.nn.utils.clip_grad_norm_(c_net.parameters(), 5.0)
        c_opt.step()

    with torch.no_grad():
        full_o = obs_to_tensor(obs_norm, obs_spec, dev, add_batch_dim=False)
        mu_f, ls_f = c_net(full_o)
        mu_np = mu_f.cpu().numpy().astype(np.float64)
        std_np = np.maximum(torch.exp(ls_f).cpu().numpy().astype(np.float64), 0.1)
        beh_probs_c = np.exp(_gaussian_log_density(acts_c, mu_np, std_np))
    return BehaviorPropensityResult(
        is_discrete=False,
        action_dim=dataset.action_dim,
        behavior_probs=beh_probs_c,
        pred_means_or_probs=mu_np,
        pred_stds=std_np,
        logged_actions=acts_c,
    )


def _bootstrap_episode_lcb(
    n: int,
    estimate: Callable[[np.ndarray], float],
    *,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Episode percentile interval, conditional on the supplied fitted nuisance models."""
    validate_bootstrap_options(0.95, n_bootstrap)
    if n == 1:
        # One trajectory identifies a point estimate but cannot measure between-episode variation.
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = [estimate(rng.integers(0, n, size=n)) for _ in range(n_bootstrap)]
    lo, hi, lcb = np.quantile(boots, [0.025, 0.975, 0.05])
    return float(lo), float(hi), float(lcb)


def _normalized_log_weights(log_weights: np.ndarray) -> np.ndarray:
    """Use a distinct offset per time step (scalar for trajectory WIS)."""
    peak = np.max(log_weights, axis=0)
    if np.any(~np.isfinite(peak)):
        raise ValueError("Importance sampling requires at least one supported trajectory at each evaluated step.")
    weights = np.exp(log_weights - peak)
    return weights / weights.sum(axis=0)


def _soft_action_distribution(
    preds: np.ndarray, action_dim: int, action_masks: Any, epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = preds.size
    masks = np.ones((n, action_dim), dtype=bool) if action_masks is None else np.asarray(action_masks, dtype=bool)
    if masks.shape != (n, action_dim):
        raise ValueError("action_masks must have one row per transition and one column per action.")
    masks = masks | ~masks.any(axis=1, keepdims=True)
    rows = np.arange(n)
    if np.any((preds < 0) | (preds >= action_dim)) or not np.all(masks[rows, preds]):
        raise ValueError("Target actions must lie in the action mask.")
    alternatives = masks.sum(axis=1) - 1
    probs = masks * (epsilon / np.maximum(alternatives, 1))[:, None]
    probs[rows, preds] = np.where(alternatives == 0, 1.0, 1.0 - epsilon)
    return probs, masks


def _step_log_importance_ratios(
    dataset: OfflineTransitionDataset,
    pred_actions: np.ndarray,
    *,
    clip_rho: float = 10.0,
    soft_eps: float = 0.05,
    propensity: BehaviorPropensityResult | None = None,
) -> np.ndarray:
    if not np.isfinite(clip_rho) or clip_rho <= 0 or not 0 <= soft_eps <= 1:
        raise ValueError("clip_rho must be positive and finite, and soft_eps must lie in [0, 1].")
    n = len(dataset)
    recorded = dataset.extra.get("behavior_probs")
    if recorded is None and propensity is None:
        propensity = fit_behavior_propensity(dataset, num_steps=60)

    if dataset.is_discrete:
        logged = dataset.actions.astype(np.int64).reshape(n)
        preds = np.asarray(pred_actions, dtype=np.int64).reshape(n)
        probs, masks = _soft_action_distribution(preds, dataset.action_dim, dataset.extra.get("action_masks"), soft_eps)
        rows = np.arange(n)
        if np.any((logged < 0) | (logged >= dataset.action_dim)):
            raise ValueError("Logged actions are outside the discrete action space.")
        if not np.all(masks[rows, logged]):
            raise ValueError("Logged actions must lie in their recorded action masks.")
        with np.errstate(divide="ignore"):
            target_log = np.log(probs[rows, logged])
    else:
        logged_actions = dataset.actions.astype(np.float64).reshape(n, dataset.action_dim)
        pred_means = np.asarray(pred_actions, dtype=np.float64).reshape(n, dataset.action_dim)
        std = np.maximum(
            propensity.pred_stds if propensity is not None and propensity.pred_stds is not None
            else np.std(logged_actions, axis=0), 0.1,
        )
        target_log = _gaussian_log_density(logged_actions, pred_means, std)
        if recorded is None and propensity is not None and propensity.pred_stds is not None:
            behavior_log = _gaussian_log_density(logged_actions, propensity.pred_means_or_probs, std)
            return np.minimum(target_log - behavior_log, np.log(clip_rho))

    if recorded is None:
        assert propensity is not None
        recorded = propensity.behavior_probs
    behavior = np.asarray(recorded, dtype=np.float64).reshape(n)
    if np.any(~np.isfinite(behavior)) or np.any(behavior <= 0) or (dataset.is_discrete and np.any(behavior > 1)):
        raise ValueError("Logged behavior probabilities/densities must be positive, finite and valid for the action space.")
    return np.minimum(target_log - np.log(behavior), np.log(clip_rho))


def evaluate_offline_wis(
    dataset: OfflineTransitionDataset,
    policy_fn: Callable[..., Any],
    *,
    gamma: float = 0.99,
    clip_rho: float = 10.0,
    soft_eps: float = 0.05,
    alpha_cvar: float = 0.05,
    propensity: BehaviorPropensityResult | None = None,
) -> dict[str, float]:
    """Estimate WIS for an epsilon-soft discrete or Gaussian-smoothed continuous target.

    Continuous targets use diagonal Gaussian densities around the predicted action,
    with fitted behavior scales or empirical action scales (minimum 0.1).
    Intervals resample trajectories conditional on the fitted model and clipping.
    """
    n = len(dataset)
    if n == 0:
        raise ValueError("OPE requires at least one observed transition.")

    episodes = _split_dataset_episodes(dataset)
    masks_raw = dataset.extra.get("action_masks")
    masks_arr = np.asarray(masks_raw, dtype=np.bool_) if masks_raw is not None else None
    pred_acts = _predict_actions_batched(policy_fn, dataset.obs, masks_arr, dataset)
    step_log_rhos = _step_log_importance_ratios(
        dataset, pred_acts, clip_rho=clip_rho, soft_eps=soft_eps, propensity=propensity
    )

    beh_returns: list[float] = []
    ep_log_weights: list[float] = []
    for idx in episodes:
        rews = dataset.rewards[idx].astype(np.float64)
        discounts = float(gamma) ** np.arange(rews.size, dtype=np.float64)
        beh_returns.append(float(np.sum(discounts * rews)))
        ep_log_weights.append(float(step_log_rhos[idx].sum()))

    beh_arr = np.asarray(beh_returns, dtype=np.float64)
    log_w_arr = np.asarray(ep_log_weights, dtype=np.float64)
    weights = _normalized_log_weights(log_w_arr)
    wis_ret = float(weights @ beh_arr)
    ess = 1.0 / float(weights @ weights)

    def resampled_wis(idx: np.ndarray) -> float:
        if np.all(np.isneginf(log_w_arr[idx])):
            # The ratio estimator is undefined for this resample.
            return float("nan")
        return float(_normalized_log_weights(log_w_arr[idx]) @ beh_arr[idx])

    ci_lo, ci_hi, lcb_95 = _bootstrap_episode_lcb(len(episodes), resampled_wis)
    return {
        "behavior_return": float(np.mean(beh_arr)) if beh_arr.size else 0.0,
        "wis_return": wis_ret,
        "wis_ci_low": ci_lo,
        "wis_ci_high": ci_hi,
        "wis_lcb_95": lcb_95,
        "effective_sample_size": ess,
        "ess_fraction": float(ess / max(1, len(episodes))),
        "cvar_alpha": compute_cvar(beh_returns, alpha=alpha_cvar),
        "num_episodes": float(len(episodes)),
    }


def _fit_fqe_models(
    dataset: OfflineTransitionDataset,
    policy_fn: Any,
    *,
    gamma: float,
    num_steps: int,
    hidden_dims: tuple[int, ...],
    lr: float,
    batch_size: int,
    seed: int,
    device: str,
    wdr_epsilon: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit FQE Q-model in batched vectorized mode and return (init_v, q_sa_all, v_s_all, v_next_all, tail_mse)."""
    n = len(dataset)
    rng = set_global_seed(seed)
    dev = resolve_device(device)
    obs_spec = dataset.resolved_obs_spec
    obs_rms = DictRunningMeanStd(obs_spec)
    obs_rms.update(dataset.obs)
    obs_rms.freeze(True)
    obs_norm = obs_rms.normalize(dataset.obs)
    next_obs_norm = obs_rms.normalize(dataset.next_obs)

    masks_raw = dataset.extra.get("action_masks")
    next_masks_raw = dataset.extra.get("next_action_masks")
    masks_arr = np.asarray(masks_raw, dtype=np.bool_) if masks_raw is not None else None
    next_masks_arr = np.asarray(next_masks_raw, dtype=np.bool_) if next_masks_raw is not None else None

    curr_acts = _predict_actions_batched(policy_fn, dataset.obs, masks_arr, dataset)
    next_acts = _predict_actions_batched(policy_fn, dataset.next_obs, next_masks_arr, dataset)

    episodes = _split_dataset_episodes(dataset)
    init_indices = np.asarray([int(ep[0]) for ep in episodes], dtype=np.int64)
    bs = min(batch_size, n)
    mses: list[float] = []

    if dataset.is_discrete:
        q_net = QNetwork(obs_spec, dataset.action_dim, hidden_dims=hidden_dims).to(dev)
        target_net = QNetwork(obs_spec, dataset.action_dim, hidden_dims=hidden_dims).to(dev)
        hard_update(q_net, target_net)
        opt = torch.optim.Adam(q_net.parameters(), lr=lr)
        b_na_all = next_acts.astype(np.int64).reshape(-1)
        b_ca_all = curr_acts.astype(np.int64).reshape(-1)
        data_a_all = dataset.actions.astype(np.int64).reshape(-1)

        for _ in range(max(1, int(num_steps))):
            idx = rng.integers(0, n, size=bs)
            bo = obs_to_tensor(slice_obs(obs_norm, idx), obs_spec, dev, add_batch_dim=False)
            ba = torch.as_tensor(data_a_all[idx], device=dev, dtype=torch.long)
            br = torch.as_tensor(dataset.rewards[idx], device=dev, dtype=torch.float32)
            bno = obs_to_tensor(slice_obs(next_obs_norm, idx), obs_spec, dev, add_batch_dim=False)
            bna = torch.as_tensor(b_na_all[idx], device=dev, dtype=torch.long)
            bt = torch.as_tensor(dataset.terminateds[idx], device=dev, dtype=torch.float32)

            with torch.no_grad():
                q_next = target_net(bno).gather(1, bna.unsqueeze(1)).squeeze(1)
                td_target = br + float(gamma) * (1.0 - bt) * q_next
            q_pred = q_net(bo).gather(1, ba.unsqueeze(1)).squeeze(1)
            loss = F.mse_loss(q_pred, td_target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), 5.0)
            opt.step()
            polyak_update(q_net, target_net, 0.02)
            mses.append(float(loss.item()))

        with torch.no_grad():
            o_all_t = obs_to_tensor(obs_norm, obs_spec, dev, add_batch_dim=False)
            no_all_t = obs_to_tensor(next_obs_norm, obs_spec, dev, add_batch_dim=False)
            q_mat = q_net(o_all_t)
            nq_mat = q_net(no_all_t)
            q_sa = q_mat.gather(1, torch.as_tensor(data_a_all, device=dev).unsqueeze(1)).squeeze(1).cpu().numpy()
            v_s = q_mat.gather(1, torch.as_tensor(b_ca_all, device=dev).unsqueeze(1)).squeeze(1).cpu().numpy()
            v_next = nq_mat.gather(1, torch.as_tensor(b_na_all, device=dev).unsqueeze(1)).squeeze(1).cpu().numpy()
            if wdr_epsilon is not None:
                p_s, _ = _soft_action_distribution(b_ca_all, dataset.action_dim, masks_arr, wdr_epsilon)
                p_next, _ = _soft_action_distribution(b_na_all, dataset.action_dim, next_masks_arr, wdr_epsilon)
                v_s = np.sum(p_s * q_mat.cpu().numpy(), axis=1)
                v_next = np.sum(p_next * nq_mat.cpu().numpy(), axis=1)
            init_vals = v_s[init_indices] if init_indices.size else np.zeros(0, dtype=np.float64)
        return init_vals, q_sa, v_s, v_next, float(np.mean(mses[-10:])) if mses else 0.0

    q_net_c = TwinQCritic(
        obs_spec, dataset.action_dim, hidden_dims=hidden_dims, action_low=dataset.action_low, action_high=dataset.action_high
    ).to(dev)
    target_net_c = TwinQCritic(
        obs_spec, dataset.action_dim, hidden_dims=hidden_dims, action_low=dataset.action_low, action_high=dataset.action_high
    ).to(dev)
    hard_update(q_net_c, target_net_c)
    opt_c = torch.optim.Adam(q_net_c.parameters(), lr=lr)
    b_na_c_all = next_acts.astype(np.float32)
    b_ca_c_all = curr_acts.astype(np.float32)

    for _ in range(max(1, int(num_steps))):
        idx = rng.integers(0, n, size=bs)
        bo = obs_to_tensor(slice_obs(obs_norm, idx), obs_spec, dev, add_batch_dim=False)
        ba = torch.as_tensor(dataset.actions[idx].astype(np.float32), device=dev, dtype=torch.float32)
        br = torch.as_tensor(dataset.rewards[idx], device=dev, dtype=torch.float32).unsqueeze(-1)
        bno = obs_to_tensor(slice_obs(next_obs_norm, idx), obs_spec, dev, add_batch_dim=False)
        bna = torch.as_tensor(b_na_c_all[idx], device=dev, dtype=torch.float32)
        bt = torch.as_tensor(dataset.terminateds[idx], device=dev, dtype=torch.float32).unsqueeze(-1)

        with torch.no_grad():
            tq1, tq2 = target_net_c(bno, bna)
            td_target = br + float(gamma) * (1.0 - bt) * torch.min(tq1, tq2)
        q1, q2 = q_net_c(bo, ba)
        loss = F.mse_loss(q1, td_target) + F.mse_loss(q2, td_target)
        opt_c.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q_net_c.parameters(), 5.0)
        opt_c.step()
        polyak_update(q_net_c, target_net_c, 0.02)
        mses.append(float(loss.item()))

    with torch.no_grad():
        o_all_t = obs_to_tensor(obs_norm, obs_spec, dev, add_batch_dim=False)
        no_all_t = obs_to_tensor(next_obs_norm, obs_spec, dev, add_batch_dim=False)
        aq1, aq2 = q_net_c(o_all_t, torch.as_tensor(dataset.actions.astype(np.float32), device=dev))
        q_sa = torch.min(aq1, aq2).squeeze(-1).cpu().numpy()
        vq1, vq2 = q_net_c(o_all_t, torch.as_tensor(b_ca_c_all, device=dev))
        v_s = torch.min(vq1, vq2).squeeze(-1).cpu().numpy()
        nq1, nq2 = q_net_c(no_all_t, torch.as_tensor(b_na_c_all, device=dev))
        v_next = torch.min(nq1, nq2).squeeze(-1).cpu().numpy()
        if wdr_epsilon is not None:
            # For a Gaussian centred at mu, A and 2*mu-A have the same law.
            # This odd control has exactly zero expectation even for nonlinear Q.
            mirror = 2 * b_ca_c_all - dataset.actions.astype(np.float32)
            mq1, mq2 = q_net_c(o_all_t, torch.as_tensor(mirror, device=dev))
            q_mirror = torch.min(mq1, mq2).squeeze(-1).cpu().numpy()
            q_sa = v_s + 0.5 * (q_sa - q_mirror)
        init_vals = v_s[init_indices] if init_indices.size else np.zeros(0, dtype=np.float64)
    return init_vals, q_sa, v_s, v_next, float(np.mean(mses[-10:])) if mses else 0.0


def evaluate_offline_fqe(
    dataset: OfflineTransitionDataset,
    policy_fn: Callable[..., Any],
    *,
    gamma: float = 0.99,
    num_steps: int = 120,
    hidden_dims: tuple[int, ...] = (64, 64),
    lr: float = 5e-4,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "auto",
    alpha_cvar: float = 0.05,
) -> dict[str, float]:
    """Batched Fitted Q-Evaluation (FQE; Le et al. 2019) with bootstrap 95% CI & LCB."""
    n = len(dataset)
    if n == 0:
        raise ValueError("OPE requires at least one observed transition.")

    episodes = _split_dataset_episodes(dataset)
    beh_returns = [
        float(np.sum((float(gamma) ** np.arange(ep.size, dtype=np.float64)) * dataset.rewards[ep].astype(np.float64)))
        for ep in episodes
    ]
    init_vals, _, v_s, _, tail_mse = _fit_fqe_models(
        dataset, policy_fn, gamma=gamma, num_steps=num_steps, hidden_dims=hidden_dims, lr=lr, batch_size=batch_size, seed=seed, device=device
    )
    ci_lo, ci_hi, lcb_95 = _bootstrap_episode_lcb(len(init_vals), lambda idx: float(np.mean(init_vals[idx])), seed=seed)
    return {
        "fqe_initial_value": float(np.mean(init_vals)) if len(init_vals) else 0.0,
        "fqe_mean_q": float(np.mean(v_s[:512])) if len(v_s) else 0.0,
        "fqe_ci_low": ci_lo,
        "fqe_ci_high": ci_hi,
        "fqe_lcb_95": lcb_95,
        "fqe_cvar_alpha": compute_cvar(init_vals, alpha=alpha_cvar),
        "fqe_bellman_mse": tail_mse,
        "behavior_return": float(np.mean(beh_returns)) if beh_returns else 0.0,
        "num_episodes": float(len(episodes)),
    }


def evaluate_offline_wdr(
    dataset: OfflineTransitionDataset,
    policy_fn: Any,
    *,
    gamma: float = 0.99,
    clip_rho: float = 10.0,
    num_fqe_steps: int = 120,
    seed: int = 42,
    n_bootstrap: int = 400,
    propensity: BehaviorPropensityResult | None = None,
) -> dict[str, float]:
    """Weighted DR with a one-sided episode-bootstrap bound conditional on fitted nuisance models."""
    n = len(dataset)
    if n == 0:
        raise ValueError("OPE requires at least one observed transition.")

    episodes = _split_dataset_episodes(dataset)
    masks_raw = dataset.extra.get("action_masks")
    masks_arr = np.asarray(masks_raw, dtype=np.bool_) if masks_raw is not None else None
    pred_acts = _predict_actions_batched(policy_fn, dataset.obs, masks_arr, dataset)
    epsilon = 0.05
    step_log_rhos = _step_log_importance_ratios(dataset, pred_acts, clip_rho=clip_rho, soft_eps=epsilon, propensity=propensity)
    init_vals, q_sa, _, v_next, _ = _fit_fqe_models(
        dataset, policy_fn, gamma=gamma, num_steps=num_fqe_steps, hidden_dims=(64, 64), lr=5e-4, batch_size=64, seed=seed, device="auto", wdr_epsilon=epsilon
    )

    max_h = max(ep.size for ep in episodes)
    m = len(episodes)
    log_weights = np.empty((m, max_h), dtype=np.float64)
    discounted_td = np.zeros((m, max_h), dtype=np.float64)
    beh_returns = np.empty(m, dtype=np.float64)
    for i, idx in enumerate(episodes):
        discounts = float(gamma) ** np.arange(idx.size)
        cumulative = np.cumsum(step_log_rhos[idx])
        log_weights[i, :idx.size] = cumulative
        # An absorbing zero-reward continuation has likelihood ratio one.
        log_weights[i, idx.size:] = cumulative[-1]
        beh_returns[i] = float(discounts @ dataset.rewards[idx])
        residuals = (
            dataset.rewards[idx].astype(np.float64)
            + float(gamma) * (1.0 - dataset.terminateds[idx]) * v_next[idx] - q_sa[idx]
        )
        discounted_td[i, :idx.size] = discounts * residuals

    def estimate(idx: np.ndarray) -> float:
        weights = _normalized_log_weights(log_weights[idx])
        return float(np.mean(init_vals[idx]) + np.sum(weights * discounted_td[idx]))

    final_weights = _normalized_log_weights(log_weights[:, -1])
    ess = 1.0 / float(final_weights @ final_weights)
    ci_lo, ci_hi, lcb_95 = _bootstrap_episode_lcb(m, estimate, n_bootstrap=n_bootstrap, seed=seed)
    return {
        "wdr_return": estimate(np.arange(m)),
        "wdr_ci_low": ci_lo,
        "wdr_ci_high": ci_hi,
        "wdr_lcb_95": lcb_95,
        "fqe_initial_value": float(np.mean(init_vals)) if init_vals.size else 0.0,
        "effective_sample_size": ess,
        "ess_fraction": float(ess / max(1, m)),
        "behavior_return": float(np.mean(beh_returns)),
        "num_episodes": float(m),
    }


def evaluate_offline_ope(
    dataset: OfflineTransitionDataset,
    policy_fn: Callable[..., Any],
    *,
    gamma: float = 0.99,
    alpha_cvar: float = 0.05,
    seed: int = 42,
    fqe_steps: int = 120,
) -> dict[str, Any]:
    """Run fitted OPE and a conditional trajectory-bootstrap lower-bound diagnostic."""
    if len(dataset) == 0:
        raise ValueError("Unified OPE requires at least one observed transition.")
    episodes = _split_dataset_episodes(dataset)
    if len(episodes) < 2:
        raise ValueError("Unified OPE requires at least two episodes for a trajectory-bootstrap interval.")
    propensity = fit_behavior_propensity(dataset, num_steps=min(80, max(20, fqe_steps)), seed=seed)
    masks_raw = dataset.extra.get("action_masks")
    masks_arr = np.asarray(masks_raw, dtype=np.bool_) if masks_raw is not None else None
    pred_acts = _predict_actions_batched(policy_fn, dataset.obs, masks_arr, dataset)
    ood_audit = propensity.score_policy_ood(pred_acts)

    wis = evaluate_offline_wis(dataset, policy_fn, gamma=gamma, alpha_cvar=alpha_cvar, propensity=propensity)
    fqe = evaluate_offline_fqe(dataset, policy_fn, gamma=gamma, num_steps=fqe_steps, seed=seed, alpha_cvar=alpha_cvar)
    wdr = evaluate_offline_wdr(dataset, policy_fn, gamma=gamma, num_fqe_steps=fqe_steps, seed=seed, propensity=propensity)
    hcope_lcb = float(min(wdr["wdr_lcb_95"], fqe["fqe_lcb_95"])) if wdr["num_episodes"] > 0 else float(wis["wis_lcb_95"])

    subgroups: dict[str, dict[str, float]] = {}
    groups_raw = dataset.extra.get("group_labels")
    if groups_raw is not None:
        g_arr = np.asarray(groups_raw).reshape(-1)
        if g_arr.shape[0] == len(dataset):
            labels = g_arr.astype(str)
            # A subgroup estimand covers contiguous segments in the original logs.
            starts = np.r_[True, labels[1:] != labels[:-1]]
            starts[[ep[0] for ep in episodes]] = True
            segment_ids = np.cumsum(starts)
            for g in sorted(set(labels.tolist())):
                idx = np.flatnonzero(labels == g)
                if idx.size == 0:
                    continue
                sub_ds = OfflineTransitionDataset(
                    obs=slice_obs(dataset.obs, idx),
                    actions=dataset.actions[idx],
                    rewards=dataset.rewards[idx],
                    next_obs=slice_obs(dataset.next_obs, idx),
                    terminateds=dataset.terminateds[idx],
                    is_discrete=dataset.is_discrete,
                    action_dim=dataset.action_dim,
                    action_low=dataset.action_low,
                    action_high=dataset.action_high,
                    obs_spec=dataset.obs_spec,
                    extra={
                        **{k: v[idx] for k, v in dataset.extra.items()
                           if k != "group_labels" and isinstance(v, np.ndarray) and v.ndim and v.shape[0] == len(dataset)},
                        "episode_ids": segment_ids[idx],
                    },
                )
                sub_wis = evaluate_offline_wis(sub_ds, policy_fn, gamma=gamma, alpha_cvar=alpha_cvar)
                subgroups[g] = {
                    "count": float(idx.size),
                    "num_segments": sub_wis["num_episodes"],
                    "mean_reward": float(np.mean(sub_ds.rewards)),
                    "behavior_return": sub_wis["behavior_return"],
                    "wis_return": sub_wis["wis_return"],
                    "cvar_alpha": sub_wis["cvar_alpha"],
                }

    return {
        "wis": wis,
        "fqe": fqe,
        "wdr": wdr,
        "ood_audit": ood_audit,
        "hcope_lcb_95": hcope_lcb,
        "interval_method": "trajectory_percentile_bootstrap_conditional_on_fitted_models",
        "primary_ope_value": wdr["wdr_return"] if wdr["num_episodes"] > 0 else (fqe["fqe_initial_value"] if fqe["num_episodes"] > 0 else wis["wis_return"]),
        "behavior_return": fqe["behavior_return"],
        "subgroups": subgroups,
    }
