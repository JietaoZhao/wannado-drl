"""Regression tests for sequence-policy objectives, fused inference and checkpoint identity."""

import numpy as np
import pytest
import torch
from torch import nn

from wannado.drl.algos.llm_and_discovered.arpo_dong2025 import ARPOConfig, train_arpo
from wannado.drl.core.checkpoint import CheckpointManager, PolicyBundle
from wannado.drl.core.obs_spec import vector_obs_spec
from wannado.drl.core.seq_lm import CausalLMPolicyAdapter, build_ref_logprob_fn, inject_lora_adapters
from wannado.drl.core.wrappers import DictRunningMeanStd, SequenceTaskEnv
from wannado.drl.deploy.exporter import export_policy_deployment


class TokenTable(nn.Module):
    """Small causal LM with a separately trainable row for each conditioning token."""

    def __init__(self, table):
        super().__init__()
        self.head = nn.Linear(len(table), len(table), bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.as_tensor(table).T)

    def forward(self, input_ids):
        return self.head(nn.functional.one_hot(input_ids, self.head.in_features).float())


def test_plain_causal_lm_reference_is_frozen_and_lora_retains_zero_copy():
    prompts = torch.tensor([[1, 2]])
    responses = torch.tensor([[1, 0]])
    torch.manual_seed(7)
    for use_lora in (False, True):
        backbone = TokenTable(torch.zeros(3, 3))
        adapted = CausalLMPolicyAdapter(inject_lora_adapters(backbone) if use_lora else backbone)
        ref = build_ref_logprob_fn(adapted)
        old_ref, _ = ref(prompts, responses, 1.0)
        with torch.no_grad():
            if use_lora:
                backbone.head.lora_B[1].fill_(3.0)
            else:
                backbone.head.weight[1].fill_(3.0)
        new_policy, _ = adapted.sequence_logprobs_and_entropy(prompts, responses)
        assert not torch.allclose(old_ref, new_policy)
        torch.testing.assert_close(ref(prompts, responses, 1.0)[0], old_ref)


def test_arpo_updates_action_after_tool_generated_eos():
    table = torch.full((5, 5), -20.0)
    table[4, 1] = table[1, 1] = table[2, 0] = table[3, 0] = 20.0
    table[0, 2:4] = 0.0
    model = TokenTable(table)
    task = SequenceTaskEnv(
        vocab_size=5,
        prompt_len=1,
        max_response_len=4,
        eos_token_id=0,
        sample_prompts_fn=lambda size, _: np.full((size, 1), 4),
        tool_trigger_token_id=1,
        tool_step_fn=lambda *_: ([0], 0.0),
        score_sequence_fn=lambda _, response: (float(response[2] == 2), {}),
    )
    result = train_arpo(
        task,
        ARPOConfig(
            total_updates=1,
            prompts_per_batch=1,
            group_size=16,
            update_epochs=1,
            entropy_branch_ratio=float("inf"),
            eval_prompts=2,
            device="cpu",
            seed=7,
        ),
        policy=model,
    )
    assert 0 < result.learning_curve[0]["episode_return"] < 1
    assert model.head.weight[2, 0] > model.head.weight[3, 0]


@pytest.mark.parametrize("cache", [False, True])
def test_right_padded_lm_generation_and_rescoring_use_last_prompt_token(cache):
    class CachedTable(TokenTable):
        def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False):
            return super().forward(input_ids), (1 if use_cache else None)

    table = 4.0 * torch.eye(4)
    adapter = CausalLMPolicyAdapter(CachedTable(table), pad_token_id=0, use_kv_cache=cache)
    prompts = torch.tensor([[1, 0, 0], [1, 2, 3]])
    sampled, old_lp = adapter.generate(prompts, 2, deterministic=True)
    assert sampled.tolist() == [[1, 1], [3, 3]]
    rescored, _ = adapter.sequence_logprobs_and_entropy(prompts, sampled)
    torch.testing.assert_close(old_lp, rescored)


def test_export_preserves_caller_model_mode_and_normalizer(tmp_path):
    spec = vector_obs_spec(3)
    rms = DictRunningMeanStd(spec)
    model = nn.Linear(3, 2)
    bundle = PolicyBundle(
        algo_id="probe",
        model=model,
        policy_kind="q_network",
        obs_spec=spec,
        action_meta={"action_dim": 2, "is_discrete": True},
        obs_rms=rms,
        policy_spec={},
        device="cpu",
    )
    model.train()
    rms.freeze(False)
    report = export_policy_deployment(bundle, tmp_path, formats=["torchscript"], num_parity_samples=2)
    assert report.passed and model.training and not rms.frozen


def test_restored_replay_matches_selected_checkpoint(tmp_path):
    class Buffer:
        def __init__(self):
            self.items = []

        def state_dict(self):
            return {"items": self.items.copy()}

        def load_state_dict(self, state):
            self.items = state["items"]

    manager = CheckpointManager(tmp_path)
    buffer = Buffer()
    args = {
        "algo_id": "probe",
        "policy_spec": {},
        "policy_kind": "q_network",
        "primary_model_key": "q",
        "models": {},
        "optimizers": {},
        "obs_spec": vector_obs_spec(1),
        "action_meta": {},
        "config": {},
        "replay_buffer": buffer,
    }
    for step in (1, 2):
        buffer.items.append(step)
        manager.save_checkpoint(step, **args, save_replay_buffer=True, tag="step")
    restored = Buffer()
    res = manager.load_checkpoint(tmp_path / "step_000000001.pt", models={}, optimizers={}, replay_buffer=restored)
    assert res["step"] == 1 and restored.items == [1]
    manager.save_checkpoint(3, **args, save_replay_buffer=False)
    empty = Buffer()
    manager.load_checkpoint(tmp_path / "last_checkpoint.pt", models={}, optimizers={}, replay_buffer=empty)
    assert not empty.items


def test_exported_q_policy_matches_eager_for_empty_and_extreme_masks(tmp_path):
    model = nn.Linear(1, 2)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.copy_(torch.tensor([-2e10, -1e10]))
    bundle = PolicyBundle(
        algo_id="probe",
        model=model,
        policy_kind="q_network",
        obs_spec=vector_obs_spec(1),
        action_meta={"action_dim": 2, "is_discrete": True},
    )
    report = export_policy_deployment(
        bundle, tmp_path, formats=["torchscript"], include_action_mask=True, num_parity_samples=2
    )
    deployed = torch.jit.load(report.torchscript_path)
    for mask, expected in (([False, False], 1), ([True, False], 0)):
        obs = np.ones((1,), dtype=np.float32)
        assert bundle.predict(obs, {"action_mask": mask}) == expected
        assert bundle.predict_batch(obs[None], np.array([mask])).item() == expected
        assert deployed(torch.from_numpy(obs[None]), torch.tensor([mask])).item() == expected


def test_native_and_reloaded_sequence_policy_stop_at_eos(tmp_path):
    from wannado.drl.core.checkpoint import load_policy
    from wannado.drl.core.networks import AutoregressiveSeqPolicy
    from wannado.drl.core.seq_lm import SequencePolicyBundle, wrap_sequence_policy

    model = AutoregressiveSeqPolicy(5, embed_dim=4, hidden_dim=8, pad_token_id=0)
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.bias.copy_(torch.tensor([-10.0, -10.0, 10.0, -10.0, -10.0]))
    model = wrap_sequence_policy(model, eos_token_id=2, pad_token_id=0)
    prompt = torch.tensor([[1, 1]])
    resp, old_lp = model.generate(prompt, 3, deterministic=True)
    assert resp.tolist() == [[2, 0, 0]] and old_lp[0, 1:].tolist() == [0.0, 0.0]
    bundle = SequencePolicyBundle(
        algo_id="probe",
        model=model,
        vocab_size=5,
        prompt_len=2,
        max_response_len=3,
        eos_token_id=2,
        pad_token_id=0,
        embed_dim=4,
        hidden_dim=8,
    )
    restored = load_policy(bundle.save(tmp_path / "seq.pt"), device="cpu", allow_legacy_pickle=False)
    assert restored.predict(prompt.numpy()).tolist() == [[2, 0, 0]]


def test_deployment_does_not_credit_an_unverified_artifact(tmp_path, monkeypatch):
    import importlib.util

    bundle = PolicyBundle(
        algo_id="probe",
        model=nn.Linear(2, 2),
        policy_kind="q_network",
        obs_spec=vector_obs_spec(2),
        action_meta={"action_dim": 2, "is_discrete": True},
    )
    empty = export_policy_deployment(bundle, tmp_path, formats=[])
    assert not empty.passed and not empty.parity_passed

    if importlib.util.find_spec("onnx") is not None:
        original_export = torch.onnx.export

        class WrongAction(nn.Module):
            def __init__(self, original):
                super().__init__()
                self.original = original

            def forward(self, obs):
                return 1 - self.original(obs)

        def wrong_export(model, *args, **kwargs):
            return original_export(WrongAction(model), *args, **kwargs)

        monkeypatch.setattr(torch.onnx, "export", wrong_export)
        bad = export_policy_deployment(bundle, tmp_path, formats=["onnx"], num_parity_samples=3, strict_onnx=True)
        assert not bad.passed and not bad.parity_passed and bad.max_abs_diff == 1.0


def test_arpo_branches_obey_same_tool_environment_and_call_budget():
    table = torch.full((5, 5), -30.0)
    table[:, 1] = table[:, 3] = 0
    observed = []
    prompt_lengths = []

    def tool(prompt, response):
        prompt_lengths.append(len(prompt))
        return [2], 1.0

    def score(prompt, response):
        observed.append(response.tolist())
        return (0.0, {})

    task = SequenceTaskEnv(
        vocab_size=5,
        prompt_len=1,
        max_response_len=8,
        sample_prompts_fn=lambda n, _: np.full((n, 1), 4),
        tool_trigger_token_id=1,
        tool_step_fn=tool,
        score_sequence_fn=score,
        max_tool_calls=3,
    )
    for budget in (0, 1, 3):
        observed.clear()
        prompt_lengths.clear()
        task.max_tool_calls = budget
        result = train_arpo(
            task,
            ARPOConfig(
                total_updates=1,
                prompts_per_batch=2,
                group_size=2,
                branch_width=24,
                entropy_branch_ratio=0,
                update_epochs=1,
                eval_prompts=2,
                device="cpu",
                seed=4,
            ),
            policy=TokenTable(table),
        )
        assert result.train_diagnostics["adaptive_branches_triggered"] > 0
        for response in observed:
            calls = 0
            for t, token in enumerate(response[:-1]):
                if token == 1 and calls < budget:
                    assert response[t + 1] == 2
                    calls += 1
            assert response.count(2) == calls
        assert all(size == 1 for size in prompt_lengths)


def test_policy_and_training_checkpoint_safe_loading_and_trusted_legacy(tmp_path):
    from pickle import UnpicklingError

    from wannado.drl.core.checkpoint import load_policy
    from wannado.drl.core.networks import QNetwork

    model = QNetwork(vector_obs_spec(2), 2)
    meta = {"is_discrete": True, "action_dim": 2}
    spec = {"net_class": "QNetwork", "init_kwargs": {"action_dim": 2}}
    manager = CheckpointManager(tmp_path)
    path = manager.save_checkpoint(
        1,
        algo_id="probe",
        policy_kind="q_network",
        policy_spec=spec,
        primary_model_key="q",
        models={"q": model},
        optimizers={},
        obs_spec=vector_obs_spec(2),
        action_meta=meta,
        config={},
        extra_state={"array": np.arange(6, dtype=np.float32).reshape(2, 3)},
    )
    safe = torch.load(path, weights_only=True)
    assert safe["step"] == 1
    assert load_policy(path, device="cpu").predict(np.zeros(2)) in (0, 1)
    state = manager.load_checkpoint(path, models={"q": model}, optimizers={})
    np.testing.assert_array_equal(state["extra_state"]["array"], np.arange(6).reshape(2, 3))
    assert isinstance(state["extra_state"]["array"], np.ndarray)
    # Historical policy metadata used benign NumPy arrays unsupported by restricted loading.
    bundle = PolicyBundle(
        algo_id="probe",
        model=model,
        policy_kind="q_network",
        obs_spec=vector_obs_spec(2),
        action_meta=meta,
        policy_spec=spec,
    )
    payload = bundle.state_payload()
    payload["config"] = {"historical": np.arange(2)}
    old = tmp_path / "legacy.pt"
    torch.save(payload, old)
    with pytest.raises(UnpicklingError):
        load_policy(old, device="cpu")
    assert load_policy(old, device="cpu", allow_legacy_pickle=True).predict(np.zeros(2)) in (0, 1)


def test_gspo_reference_penalty_pulls_policy_back_after_large_update(monkeypatch):
    from wannado.drl.algos.llm_and_discovered.gspo_zheng2025 import GSPOConfig, train_gspo

    table = torch.full((5, 5), -30.0)
    table[4, 2:4] = 0
    model = TokenTable(table)
    gradients = []
    original_step = torch.optim.Adam.step

    def record_step(opt, *args, **kwargs):
        gradients.append(float(model.head.weight.grad[2, 4]))
        return original_step(opt, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", record_step)
    task = SequenceTaskEnv(
        vocab_size=5,
        prompt_len=1,
        max_response_len=1,
        sample_prompts_fn=lambda n, _: np.full((n, 1), 4),
        score_sequence_fn=lambda p, response: (float(response[0] == 2), {}),
    )
    train_gspo(
        task,
        GSPOConfig(
            total_updates=1,
            prompts_per_batch=1,
            group_size=16,
            update_epochs=2,
            lr=200.0,
            kl_coef=1.0,
            device="cpu",
            seed=7,
            eval_prompts=1,
        ),
        policy=model,
    )
    assert gradients[0] < 0 < gradients[1]


def test_arpo_extreme_tool_only_reference_ratio_does_not_contaminate_gradients():
    table = torch.full((5, 5), -200.0)
    table[4, 1] = table[1, 1] = table[0, 2] = table[0, 3] = 0
    ref = table.clone()
    ref[1, 0], ref[1, 1] = 0.0, -200.0
    policy = TokenTable(table)
    task = SequenceTaskEnv(
        vocab_size=5,
        prompt_len=1,
        max_response_len=3,
        sample_prompts_fn=lambda n, _: np.full((n, 1), 4),
        tool_trigger_token_id=1,
        tool_step_fn=lambda *_: ([0], 0.0),
        score_sequence_fn=lambda _, response: (float(response[-1] == 2), {}),
    )
    train_arpo(
        task,
        ARPOConfig(
            total_updates=1,
            prompts_per_batch=1,
            group_size=16,
            entropy_branch_ratio=float("inf"),
            update_epochs=1,
            device="cpu",
            eval_prompts=1,
            seed=7,
        ),
        policy=policy,
        ref_policy=TokenTable(ref),
    )
    assert torch.isfinite(policy.head.weight).all()


@pytest.mark.parametrize("raw_mean,expected", [(0.25, 16.25), (2.0, 20.0)])
def test_continuous_actor_affine_box_matches_fused_runtime(tmp_path, raw_mean, expected):
    import importlib.util

    from wannado.drl.core.networks import ContinuousActorCritic

    spec = vector_obs_spec(2)
    lo, hi = np.array([10.0]), np.array([20.0])
    model = ContinuousActorCritic(spec, 1, action_low=lo, action_high=hi)
    with torch.no_grad():
        model.actor_mean[-1].weight.zero_()
        model.actor_mean[-1].bias.fill_(raw_mean)
    bundle = PolicyBundle(
        algo_id="ppo",
        model=model,
        policy_kind="actor_critic",
        obs_spec=spec,
        action_meta={"is_discrete": False, "action_dim": 1, "action_low": lo, "action_high": hi},
    )
    formats = ["torchscript", "onnx"] if importlib.util.find_spec("onnx") else ["torchscript"]
    report = export_policy_deployment(bundle, tmp_path, formats=formats, num_parity_samples=3, strict_onnx=True)
    assert report.passed and report.max_abs_diff < 1e-5
    obs = np.array([0.2, 0.1], dtype=np.float32)
    np.testing.assert_allclose(bundle.predict(obs), [expected])
    np.testing.assert_allclose(bundle.predict_batch(obs[None]), [[expected]])


def test_training_mode_dropout_rollout_rescoring_matches_with_gradients():
    class DropLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = nn.Dropout(0.6)
            self.emb = nn.Embedding(5, 5)

        def forward(self, input_ids):
            return self.dropout(self.emb(input_ids))

    torch.manual_seed(4)
    backbone = DropLM()
    backbone.emb.eval()
    policy = CausalLMPolicyAdapter(backbone)
    prompts = torch.tensor([[1, 2], [2, 3], [3, 4]])
    responses, old = policy.generate(prompts, 4)
    new, _ = policy.sequence_logprobs_and_entropy(prompts, responses)
    torch.testing.assert_close(old, new)
    new.sum().backward()
    assert backbone.emb.weight.grad.abs().sum() > 0
    assert backbone.training and backbone.dropout.training and not backbone.emb.training
