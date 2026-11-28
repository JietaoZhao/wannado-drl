"""ARPO: Agentic Reinforced Policy Optimization (Dong et al., arXiv:2507.19849).

Original single-file modular implementation for wannado-drl.

[Lineage & Intuition]
- Family / Tier : llm_and_discovered / S (Adaptive Rollout Tool-Use Agentic RL)
- Parent        : `grpo` (Shao et al., 2024)
- Key Diff      : Multi-turn tool-using agents experience sharp policy entropy spikes
                  right after receiving external tool observations. ARPO introduces:
                  1. Entropy-based Adaptive Rollout: monitors post-tool entropy H_t and
                     forks local branch continuations ONLY at high-uncertainty tool steps
                     to focus exploration budget where it matters.
                  2. Advantage Attribution: contrasts branched sub-trajectories locally and
                     blends step-level credit with global group-relative advantages.
- Note on Naming:
    Implements Dong et al. (2025) "Agentic Reinforced Policy Optimization" (arXiv:2507.19849)
    for tool-use reasoning agents (distinct from Lu et al., arXiv:2505.16282 GUI replay ARPO).
- Extension Hook [AI-Prompt Hook]:
    1. Supply custom `SequenceTaskEnv(tool_step_fn=...)` for multi-turn Python/search/DB tool loops.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch.distributions import Categorical

from wannado.drl.core.networks import AutoregressiveSeqPolicy
from wannado.drl.core.seq_lm import SequencePolicyBundle, build_ref_logprob_fn, wrap_sequence_policy
from wannado.drl.core.types import AlgoCitation, AlgoMeta, TrainResult
from wannado.drl.core.utils import eval_mode, resolve_device, set_global_seed
from wannado.drl.core.wrappers import SequenceTaskEnv
from wannado.drl.mdp.baselines import evaluate_sequence_task

META = AlgoMeta(
    id="arpo",
    name="Agentic Reinforced Policy Optimization (ARPO)",
    family="llm_and_discovered",
    paradigm="group_relative",
    tier="S",
    on_policy=True,
    sample_efficiency="high",
    action_spaces=("autoregressive_sequence",),
    env_modalities=("agentic_tool_use", "reasoning_sequence", "llm_rl"),
    supports_action_mask=False,
    supports_recurrent=True,
    parent_id="grpo",
    diff_from_parent="Adds entropy-triggered local branching after tool observations and stepwise advantage attribution.",
    summary_plain="Focuses rollout branching on uncertain post-tool steps, halving tool budget relative to naive full-trajectory sampling.",
    when_to_use="Multi-turn agentic / tool-calling sequence policies where external tool feedback spikes policy uncertainty.",
    when_not_to_use="Single-turn non-tool tasks (`dapo` / `gspo`), GUI experience replay (Lu et al. 2025), or continuous control (`sac`).",
    hyperparam_intuition={
        "entropy_branch_ratio": "Multiplier over initial entropy triggering partial local rollouts after tool calls.",
        "branch_width": "Number of local continuations spawned at high-entropy tool steps.",
        "group_size": "Global trajectory rollouts per prompt.",
    },
    extension_hooks=(
        "Plug in external simulator/API callback via `SequenceTaskEnv.tool_step_fn`",
        "Combine ARPO's adaptive branching with GSPO sequence-level ratios",
    ),
    module_path="wannado.drl.algos.llm_and_discovered.arpo_dong2025",
    citation=AlgoCitation(
        key="dong2025arpo",
        title="Agentic Reinforced Policy Optimization",
        authors="Guanting Dong, Hangyu Mao, Kai Ma, Licheng Bao, Yifei Chen, Zhongyuan Wang, et al.",
        venue="arXiv preprint arXiv:2507.19849",
        year=2025,
        url="https://arxiv.org/abs/2507.19849",
        bibtex=(
            "@article{dong2025arpo,\n"
            "  title={Agentic Reinforced Policy Optimization},\n"
            "  author={Dong, Guanting and Mao, Hangyu and Ma, Kai and Bao, Licheng and Chen, Yifei and Wang, Zhongyuan and others},\n"
            "  journal={arXiv preprint arXiv:2507.19849},\n"
            "  year={2025},\n"
            "  url={https://arxiv.org/abs/2507.19849}\n"
            "}"
        ),
        ieee='G. Dong et al., "Agentic reinforced policy optimization," arXiv:2507.19849, 2025.',
        apa="Dong, G., Mao, H., Ma, K., Bao, L., Chen, Y., Wang, Z., et al. (2025). Agentic reinforced policy optimization. arXiv:2507.19849.",
    ),
)


@dataclass
class ARPOConfig:
    total_updates: int = 80
    prompts_per_batch: int = 6
    group_size: int = 4
    branch_width: int = 2
    max_branches_per_prompt: int = 2
    entropy_branch_ratio: float = 0.85
    branch_adv_weight: float = 0.5
    update_epochs: int = 2
    lr: float = 2e-3
    clip_coef: float = 0.2
    kl_coef: float = 0.03
    temperature: float = 1.0
    embed_dim: int = 48
    hidden_dim: int = 64
    eval_prompts: int = 24
    device: str = "auto"
    seed: int = 42


@dataclass
class _Rollout:
    tokens: torch.Tensor
    logprobs: torch.Tensor
    entropy: torch.Tensor
    action_mask: torch.Tensor
    tool_rewards: torch.Tensor
    branch_steps: list[int | None]
    calls_before: list[list[int]]
    tool_token_count: int


def _rollout_with_entropy(
    model: Any,
    prompts_t: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    tool_step_fn: Any = None,
    *,
    tool_trigger_token_id: int | None = None,
    max_tool_calls: int = 2,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    response_prefix: torch.Tensor | None = None,
    initial_tool_calls: int = 0,
) -> _Rollout:
    """Multi-turn rollout capturing injected tool observations with explicit ``action_loss_mask`` masking."""
    batch_sz = int(prompts_t.shape[0])
    prefix_len = 0 if response_prefix is None else int(response_prefix.shape[1])
    cur = prompts_t if response_prefix is None else torch.cat([prompts_t, response_prefix], dim=1)
    toks: list[torch.Tensor] = []
    lps: list[torch.Tensor] = []
    ents: list[torch.Tensor] = []
    action_masks: list[torch.Tensor] = []
    tool_rewards = torch.zeros(batch_sz, device=prompts_t.device, dtype=torch.float32)

    obs_queues: list[list[int]] = [[] for _ in range(batch_sz)]
    tool_calls_used = [initial_tool_calls] * batch_sz
    calls_before = []
    tool_token_count = 0
    branch_steps: list[int | None] = [None for _ in range(batch_sz)]
    finished = torch.zeros(batch_sz, device=prompts_t.device, dtype=torch.bool)
    fill_id = int(pad_token_id) if pad_token_id is not None else (int(eos_token_id) if eos_token_id is not None else 0)

    with torch.no_grad():
        for t in range(max_new_tokens):
            calls_before.append(tool_calls_used.copy())
            logits = model.forward_logits(cur)[:, -1, :] / max(float(temperature), 1e-4)
            dist = Categorical(logits=logits)
            sampled_tok = dist.sample()
            sampled_lp = dist.log_prob(sampled_tok)
            step_ent = dist.entropy()

            step_tok = sampled_tok.clone()
            step_lp = sampled_lp.clone()
            step_mask = (~finished).to(torch.float32)

            for b in range(batch_sz):
                if bool(finished[b].item()):
                    step_tok[b] = fill_id
                    step_lp[b] = 0.0
                    step_mask[b] = 0.0
                    continue
                if obs_queues[b]:
                    # Tool observation token injected into context -> zero out policy gradient loss mask!
                    step_tok[b] = int(obs_queues[b].pop(0))
                    tool_token_count += 1
                    step_lp[b] = 0.0
                    step_mask[b] = 0.0
                    if not obs_queues[b] and t + 1 < max_new_tokens:
                        branch_steps[b] = t + 1

            toks.append(step_tok.unsqueeze(1))
            lps.append(step_lp.unsqueeze(1))
            ents.append(step_ent.unsqueeze(1))
            action_masks.append(step_mask.unsqueeze(1))
            cur = torch.cat([cur, step_tok.unsqueeze(1)], dim=1)

            if eos_token_id is not None:
                # Only agent-emitted tokens trigger EOS termination
                finished = finished | ((step_tok == int(eos_token_id)) & (step_mask > 0.5))

            if tool_step_fn is not None and t < max_new_tokens - 1:
                for b in range(batch_sz):
                    if bool(finished[b].item()) or obs_queues[b] or step_mask[b].item() < 0.5:
                        continue
                    if tool_calls_used[b] >= max(0, int(max_tool_calls)):
                        continue
                    should_trigger = (
                        int(step_tok[b].item()) == int(tool_trigger_token_id)
                        if tool_trigger_token_id is not None
                        else (prefix_len + t == (prefix_len + max_new_tokens) // 2 - 1)
                    )
                    if not should_trigger:
                        continue
                    obs_toks, step_r = tool_step_fn(
                        prompts_t[b].cpu().numpy(),
                        cur[b, prompts_t.shape[1] :].cpu().tolist(),
                    )
                    tool_calls_used[b] += 1
                    tool_rewards[b] += float(step_r)
                    rem_slots = max_new_tokens - 1 - t
                    if obs_toks and rem_slots > 0:
                        obs_queues[b].extend(int(x) for x in list(obs_toks)[:rem_slots])
                    elif branch_steps[b] is None:
                        branch_steps[b] = t + 1

    return _Rollout(
        torch.cat(toks, dim=1),
        torch.cat(lps, dim=1),
        torch.cat(ents, dim=1),
        torch.cat(action_masks, dim=1),
        tool_rewards,
        branch_steps,
        calls_before,
        tool_token_count,
    )


def train_arpo(
    task: SequenceTaskEnv,
    config: ARPOConfig | None = None,
    *,
    policy: Any | None = None,
    ref_policy: Any | None = None,
) -> TrainResult:
    """Train ARPO with real multi-turn tool observation injection, loss masking & entropy-based branching."""
    cfg = config or ARPOConfig()
    rng = set_global_seed(cfg.seed)
    dev = resolve_device(cfg.device)

    max_seq_len = max(128, int(task.prompt_len) + int(task.max_response_len) + 8)
    raw_model = (
        policy
        if policy is not None
        else AutoregressiveSeqPolicy(
            task.vocab_size,
            embed_dim=cfg.embed_dim,
            hidden_dim=cfg.hidden_dim,
            max_seq_len=max_seq_len,
            pad_token_id=task.pad_token_id,
        )
    )
    model = wrap_sequence_policy(raw_model, pad_token_id=task.pad_token_id, eos_token_id=task.eos_token_id).to(dev)
    wrapped_ref = (
        wrap_sequence_policy(ref_policy, pad_token_id=task.pad_token_id, eos_token_id=task.eos_token_id).to(dev)
        if ref_policy is not None
        else None
    )
    ref_logprob_fn = build_ref_logprob_fn(model, wrapped_ref)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params or model.parameters(), lr=cfg.lr)
    t0 = time.perf_counter()
    learning_curve: list[dict[str, float]] = []
    ent_hist: list[float] = []
    branch_counts = 0
    total_rollouts = 0
    masked_tool_tokens_total = 0

    for step in range(1, cfg.total_updates + 1):
        prompts_np = task.sample_prompts(cfg.prompts_per_batch, rng)
        prompts_rep = np.repeat(prompts_np, cfg.group_size, axis=0)
        prompts_t = torch.as_tensor(prompts_rep, device=dev, dtype=torch.long)

        rollout = _rollout_with_entropy(
            model,
            prompts_t,
            task.max_response_len,
            cfg.temperature,
            tool_step_fn=task.tool_step_fn,
            tool_trigger_token_id=task.tool_trigger_token_id,
            max_tool_calls=task.max_tool_calls,
            eos_token_id=task.eos_token_id,
            pad_token_id=task.pad_token_id,
        )
        resp_t, old_lps = rollout.tokens, rollout.logprobs
        act_loss_mask, tool_rews = rollout.action_mask, rollout.tool_rewards
        masked_tool_tokens_total += rollout.tool_token_count
        resp_np = resp_t.cpu().numpy()
        total_rollouts += int(resp_np.shape[0])

        rews_np = np.array(
            [task.score_sequence(prompts_rep[i], resp_np[i])[0] + float(tool_rews[i].item()) for i in range(resp_np.shape[0])],
            dtype=np.float32,
        )
        rews_grp = rews_np.reshape(cfg.prompts_per_batch, cfg.group_size)
        global_adv = (rews_grp - rews_grp.mean(axis=1, keepdims=True)) / (rews_grp.std(axis=1, keepdims=True) + 1e-6)
        token_adv = np.repeat(global_adv.reshape(-1, 1), task.max_response_len, axis=1)

        # [AI-Prompt Hook]: Entropy-based adaptive local branching at post-tool / uncertain mid-trajectory steps.
        extra_prompts: list[torch.Tensor] = []
        extra_resps: list[torch.Tensor] = []
        extra_old_lps: list[torch.Tensor] = []
        extra_act_masks: list[torch.Tensor] = []
        extra_advs: list[np.ndarray] = []
        default_split = max(1, task.max_response_len // 2)
        if task.max_response_len >= 2:
            for p_idx in range(cfg.prompts_per_batch):
                base_i = p_idx * cfg.group_size
                b_step = rollout.branch_steps[base_i]
                split_t = int(b_step) if (b_step is not None and 1 <= b_step < task.max_response_len) else default_split
                h_init = float(rollout.entropy[base_i, 0].item())
                h_mid = float(rollout.entropy[base_i, split_t].item())
                if act_loss_mask[base_i, split_t].item() and cfg.max_branches_per_prompt > 0 and h_mid >= cfg.entropy_branch_ratio * max(h_init, 1e-4):
                    branch_prompts = prompts_t[base_i : base_i + 1].repeat(cfg.branch_width, 1)
                    prefix = resp_t[base_i : base_i + 1, :split_t].repeat(cfg.branch_width, 1)
                    tail = _rollout_with_entropy(
                        model,
                        branch_prompts,
                        task.max_response_len - split_t,
                        cfg.temperature,
                        tool_step_fn=task.tool_step_fn,
                        tool_trigger_token_id=task.tool_trigger_token_id,
                        max_tool_calls=task.max_tool_calls,
                        eos_token_id=task.eos_token_id,
                        pad_token_id=task.pad_token_id,
                        response_prefix=prefix,
                        initial_tool_calls=rollout.calls_before[split_t][base_i],
                    )
                    masked_tool_tokens_total += tail.tool_token_count
                    branch_resps = torch.cat([prefix, tail.tokens], dim=1)
                    branch_old_lp = torch.cat([old_lps[base_i : base_i + 1, :split_t].repeat(cfg.branch_width, 1), tail.logprobs], dim=1)
                    branch_mask = torch.cat(
                        [act_loss_mask[base_i : base_i + 1, :split_t].repeat(cfg.branch_width, 1), tail.action_mask],
                        dim=1,
                    )

                    b_rews = np.array(
                        [task.score_sequence(prompts_np[p_idx], branch_resps[k].cpu().numpy())[0] + tail.tool_rewards[k].item()
                         for k in range(cfg.branch_width)],
                        dtype=np.float32,
                    )
                    b_adv = (b_rews - b_rews.mean()) / (b_rews.std() + 1e-6)
                    adv_mat = np.zeros((cfg.branch_width, task.max_response_len), dtype=np.float32)
                    adv_mat[:, :split_t] = global_adv[p_idx, 0] * (1.0 - cfg.branch_adv_weight)
                    adv_mat[:, split_t:] = b_adv[:, None]

                    extra_prompts.append(branch_prompts)
                    extra_resps.append(branch_resps)
                    extra_old_lps.append(branch_old_lp)
                    extra_act_masks.append(branch_mask)
                    extra_advs.append(adv_mat)
                    branch_counts += 1
                    total_rollouts += cfg.branch_width

        all_prompts = torch.cat([prompts_t, *extra_prompts], dim=0) if extra_prompts else prompts_t
        all_resps = torch.cat([resp_t, *extra_resps], dim=0) if extra_resps else resp_t
        all_old_lps = torch.cat([old_lps, *extra_old_lps], dim=0) if extra_old_lps else old_lps
        all_act_masks = torch.cat([act_loss_mask, *extra_act_masks], dim=0) if extra_act_masks else act_loss_mask
        all_adv = torch.as_tensor(
            np.concatenate([token_adv, *extra_advs], axis=0) if extra_advs else token_adv,
            device=dev,
            dtype=torch.float32,
        )

        # Exclude post-EOS padding AND injected tool observation tokens from policy gradient loss & KL
        valid_mask = all_act_masks
        mask_denom = valid_mask.sum().clamp(min=1.0)

        with torch.no_grad():
            ref_lps, _ = ref_logprob_fn(all_prompts, all_resps, cfg.temperature)

        for _ in range(cfg.update_epochs):
            new_lps, entropy = model.sequence_logprobs_and_entropy(all_prompts, all_resps, temperature=cfg.temperature)
            ratio = torch.exp((new_lps - all_old_lps).masked_fill(~valid_mask.bool(), 0.0))
            pg_obj = torch.min(ratio * all_adv, torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * all_adv)
            log_ref = (ref_lps - new_lps).masked_fill(~valid_mask.bool(), 0.0)
            kl_k3 = torch.expm1(log_ref) - log_ref
            loss = -((pg_obj - cfg.kl_coef * kl_k3) * valid_mask).sum() / mask_denom

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params or list(model.parameters()), 1.0)
            optimizer.step()
            ent_hist.append(float(((entropy * valid_mask).sum() / mask_denom).item()))

        if step % max(1, cfg.total_updates // 10) == 0 or step == cfg.total_updates:
            learning_curve.append({"step": float(step), "episode_return": float(np.mean(rews_np))})

    def generate_fn(prompts_in: np.ndarray) -> np.ndarray:
        p_t = torch.as_tensor(prompts_in, device=dev, dtype=torch.long)
        with eval_mode(model), torch.no_grad():
            if task.tool_step_fn is None:
                resp, _ = model.generate(p_t, task.max_response_len, deterministic=True)
            else:
                resp = _rollout_with_entropy(
                    model,
                    p_t,
                    task.max_response_len,
                    max(cfg.temperature, 1e-4),
                    tool_step_fn=task.tool_step_fn,
                    tool_trigger_token_id=task.tool_trigger_token_id,
                    max_tool_calls=task.max_tool_calls,
                    eos_token_id=task.eos_token_id,
                    pad_token_id=task.pad_token_id,
                ).tokens
        return resp.cpu().numpy()

    eval_stats = evaluate_sequence_task(task, generate_fn, num_prompts=cfg.eval_prompts, seed=cfg.seed + 10_000)
    cfg_dict = asdict(cfg)
    seq_bundle = (
        SequencePolicyBundle(
            algo_id=META.id,
            model=model,
            vocab_size=task.vocab_size,
            prompt_len=task.prompt_len,
            max_response_len=task.max_response_len,
            eos_token_id=task.eos_token_id,
            pad_token_id=task.pad_token_id,
            embed_dim=model.embed_dim,
            hidden_dim=model.hidden_dim,
            max_seq_len=model.max_seq_len,
            num_layers=model.num_layers,
            config=cfg_dict,
            device=dev,
        )
        if isinstance(model, AutoregressiveSeqPolicy)
        else None
    )

    return TrainResult(
        algo_id=META.id,
        seed=cfg.seed,
        total_timesteps=total_rollouts,
        elapsed_seconds=time.perf_counter() - t0,
        policy_fn=generate_fn,
        model=model,
        config=cfg_dict,
        learning_curve=learning_curve,
        train_diagnostics={
            "mean_entropy": float(np.mean(ent_hist)) if ent_hist else 0.0,
            "final_entropy": float(ent_hist[-1]) if ent_hist else 0.0,
            "adaptive_branches_triggered": branch_counts,
            "masked_tool_obs_tokens": masked_tool_tokens_total,
        },
        eval_stats=eval_stats,
        policy_bundle=seq_bundle,
    )
