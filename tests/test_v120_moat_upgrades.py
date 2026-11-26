"""Verification suite for all 5 commercial-grade wannado-drl v1.2.0 moat upgrades."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from torch import nn

from wannado.drl import (
    ARPOConfig,
    AutoregressiveSeqPolicy,
    CBFActionFilter,
    CostCriticSafetyFilter,
    GRPOConfig,
    LinearConstraintSpec,
    MAPPOConfig,
    OfflineTransitionDataset,
    PPOConfig,
    QMIXConfig,
    RuntimeSafetyShield,
    SequenceTaskEnv,
    Sim2RealPerturbation,
    TrainResult,
    TwinQCritic,
    VDNConfig,
    audit_drl_rigor,
    build_drl_dossier,
    compare_drl_verdicts,
    evaluate_offline_ope,
    evaluate_offline_wdr,
    evaluate_sim2real_envelope,
    export_drl_sarif,
    fit_behavior_propensity,
    inject_lora_adapters,
    load_policy,
    run_marl_probes,
    run_mdp_probes,
    run_sequence_probes,
    train_arpo,
    train_grpo,
    train_mappo,
    train_ppo,
    train_qmix,
    train_vdn,
    verify_drl_dossier_integrity,
)
from wannado.drl.cli import main as cli_main


class _MockHFCausalLM(nn.Module):
    """HuggingFace CausalLM duck-type supporting attention_mask + past_key_values KV cache."""

    def __init__(self, vocab_size: int = 16, hidden: int = 24) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del attention_mask
        h = self.emb(input_ids)
        if past_key_values is not None:
            # Causal state summary plus residual on new step
            h_mean = torch.tanh(self.proj(h + 0.1 * past_key_values))
        else:
            h_mean = torch.tanh(self.proj(h))
        logits = self.head(h_mean)
        next_kv = h_mean[:, -1:, :].detach() if use_cache else None
        return SimpleNamespace(logits=logits, past_key_values=next_kv)


class _DictLookaheadLeakEnv(gym.Env):
    """Dict-observation env hiding next-step price inside obs['orderbook']."""

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Dict(
            {
                "position": spaces.Box(-10.0, 10.0, shape=(2,), dtype=np.float32),
                "orderbook": spaces.Box(-100.0, 100.0, shape=(2,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Discrete(2)
        self._rng = np.random.default_rng(0)
        self._prices = np.zeros(80, dtype=np.float32)
        self._t = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._prices = 20.0 + np.cumsum(self._rng.normal(0.0, 1.0, size=79)).astype(np.float32)
        self._t = 0
        obs = {
            "position": np.array([0.1, 0.2], dtype=np.float32),
            "orderbook": np.array([self._prices[0], self._prices[1]], dtype=np.float32),
        }
        return obs, {}

    def step(self, action: int):
        rew = float((self._prices[self._t + 1] - self._prices[self._t]) * (1.0 if action == 1 else -1.0))
        self._t += 1
        obs = {
            "position": np.array([float(action), 0.2], dtype=np.float32),
            "orderbook": np.array([self._prices[self._t], self._prices[self._t + 1]], dtype=np.float32),
        }
        return obs, rew, False, self._t >= 35, {}


class _MaskedLeakedMARLEnv:
    """MARL env with per-agent action masks and optional planted future lookahead leak."""

    possible_agents = ("a0", "a1")

    def __init__(self, *, leak_future: bool = False) -> None:
        self._leak = leak_future
        self._rng = np.random.default_rng(0)
        self._series = np.zeros(80, dtype=np.float32)
        self._t = 0

    def observation_space(self, _agent: str):
        return spaces.Box(-50.0, 50.0, shape=(3,), dtype=np.float32)

    def action_space(self, _agent: str):
        return spaces.Discrete(3)

    def _obs(self) -> dict[str, np.ndarray]:
        p_t = float(self._series[self._t])
        p_next = float(self._series[self._t + 1]) if self._leak else float(self._rng.normal(0.0, 0.1))
        return {
            "a0": np.array([p_t, p_next, 0.5], dtype=np.float32),
            "a1": np.array([p_t, 0.1 * (self._t % 5), -0.5], dtype=np.float32),
        }

    def _masks(self) -> dict[str, np.ndarray]:
        # Forbidden action index 2 across both agents
        return {
            "a0": np.array([True, True, False], dtype=np.bool_),
            "a1": np.array([True, True, False], dtype=np.bool_),
        }

    def reset(self, seed: int | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._series = 10.0 + np.cumsum(self._rng.normal(0.0, 1.0, size=79)).astype(np.float32)
        self._t = 0
        return self._obs(), {"action_masks": self._masks()}

    def step(self, actions: dict[str, int]):
        assert int(actions["a0"]) != 2 and int(actions["a1"]) != 2
        coop = 1.0 if (int(actions["a0"]) == 1 and int(actions["a1"]) == 1) else -0.2
        self._t += 1
        trunc = self._t >= 8
        return (
            self._obs(),
            {"a0": coop, "a1": coop},
            {"a0": False, "a1": False},
            {"a0": trunc, "a1": trunc},
            {"action_masks": self._masks()},
        )


class _OneStepDelaySensitiveEnv(gym.Env):
    """Target tracking env where 1-step action delay or gain error breaks return without stabilization."""

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Box(-2.0, 2.0, shape=(1,), dtype=np.float32)
        self._rng = np.random.default_rng(0)
        self._t = 0
        self._target = 1.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._t = 0
        self._target = float(self._rng.choice([-1.0, 1.0]))
        return np.array([self._target], dtype=np.float32), {}

    def step(self, action):
        a = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -2.0, 2.0))
        rew = float(1.0 - (a - self._target) ** 2)
        self._t += 1
        self._target = -self._target  # Alternating tracking reference exposes obs/action delay immediately
        return np.array([self._target], dtype=np.float32), rew, False, self._t >= 6, {}


class TestV120MoatUpgrades(unittest.TestCase):
    def test_moat1_causallm_lora_zero_copy_and_arpo_tool_masking(self) -> None:
        base_lm = _MockHFCausalLM(vocab_size=12, hidden=24)
        lora_lm = inject_lora_adapters(base_lm, rank=2, alpha=4.0, target_names=("proj",))
        base_params_frozen = [p for n, p in lora_lm.named_parameters() if "lora_" not in n]
        self.assertTrue(all(not p.requires_grad for p in base_params_frozen))

        task = SequenceTaskEnv(vocab_size=12, prompt_len=4, max_response_len=6, task_name="LoRAVerifiable")
        res = train_grpo(
            task,
            config=GRPOConfig(total_updates=4, prompts_per_batch=3, group_size=2, update_epochs=1, eval_prompts=4, seed=1),
            policy=lora_lm,
        )
        self.assertIsNotNone(res.eval_stats)
        self.assertTrue(all(not p.requires_grad for p in base_lm.head.parameters()))

        # Multi-turn ARPO must inject tool observation tokens into sequences and record nonzero masked tool tokens
        tool_obs_seq = [7, 8]

        def _tool_step(_prompt: np.ndarray, _prefix: list[int]) -> tuple[list[int], float]:
            return tool_obs_seq, 0.25

        arpo_task = SequenceTaskEnv(
            vocab_size=12,
            prompt_len=4,
            max_response_len=6,
            tool_step_fn=_tool_step,
            tool_trigger_token_id=None,
            task_name="ARPOInjectedObs",
        )
        arpo_res = train_arpo(
            arpo_task,
            config=ARPOConfig(total_updates=4, prompts_per_batch=3, group_size=2, update_epochs=1, eval_prompts=4, seed=2),
            policy=AutoregressiveSeqPolicy(12, embed_dim=24, hidden_dim=32, max_seq_len=32, num_layers=2),
        )
        self.assertGreater(arpo_res.train_diagnostics["masked_tool_obs_tokens"], 0)
        self.assertIsNotNone(arpo_res.policy_bundle)
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "arpo_seq.pt"
            arpo_res.save_policy(sp)
            reloaded = load_policy(sp, allow_legacy_pickle=False)
            pred = reloaded.predict(np.array([1, 2, 3, 4], dtype=np.int64))
            self.assertEqual(pred.shape, (6,))

    def test_moat2_runtime_safety_shield_and_sim2real_envelope(self) -> None:
        # 1. Continuous Linear Polytope + Slew Rate + CostCritic + CBF RuntimeSafetyShield
        unsafe_base = lambda _o, _i=None: np.array([1.0, 1.0], dtype=np.float32)  # sum = 2.0 > 0.6!
        lin = LinearConstraintSpec(A=np.array([[1.0, 1.0]]), b=np.array([0.6]), max_action_delta=0.25)
        cost_q = TwinQCritic(2, 2, hidden_dims=(16, 16), action_low=np.array([-1.0, -1.0]), action_high=np.array([1.0, 1.0]))
        c_filter = CostCriticSafetyFilter(cost_q, step_cost_limit=10.0)
        cbf = CBFActionFilter(
            barrier_fn=lambda o: 1.0 - float(np.sum(np.square(o))),
            next_state_fn=lambda o, a: np.asarray(o, dtype=np.float32) + 0.1 * a,
            alpha_cbf=0.5,
        )
        shield = RuntimeSafetyShield(
            unsafe_base,
            linear_constraints=lin,
            cost_critic_filter=c_filter,
            cbf_filter=cbf,
            action_low=[-1.0, -1.0],
            action_high=[1.0, 1.0],
        )
        shield.reset()
        o0 = np.array([0.5, 0.5], dtype=np.float32)
        a_safe = shield(o0, {})
        self.assertLessEqual(float(a_safe[0] + a_safe[1]), 0.6 + 1e-4)
        self.assertGreater(shield.telemetry()["shield_interventions"], 0)
        self.assertLessEqual(shield.telemetry()["max_post_constraint_violation"], 1e-3)

        # Discrete action shield enforces safe_action_mask_fn
        disc_shield = RuntimeSafetyShield(
            lambda _o, _i=None: 2,
            safe_action_mask_fn=lambda _o, _i: np.array([True, False, False], dtype=np.bool_),
        )
        self.assertEqual(disc_shield(np.zeros(2), {}), 0)

        # 2. Sim-to-Real envelope detects delay degradation on tracking environment
        perfect_policy = lambda obs, _info: np.clip(obs, -2.0, 2.0).astype(np.float32)
        rep = evaluate_sim2real_envelope(
            _OneStepDelaySensitiveEnv,
            perfect_policy,
            perturbations=[
                Sim2RealPerturbation(name="nominal"),
                Sim2RealPerturbation(name="delayed", action_delay_steps=1),
            ],
            num_episodes=4,
            min_retention_ratio=0.65,
        )
        self.assertGreater(rep.nominal_mean_return, 5.5)
        self.assertLess(rep.worst_case_return, 0.0)
        self.assertFalse(rep.passed)
        self.assertIn("sim2real_degradation_exceeds_threshold", rep.red_flags)

    def test_moat3_hcope_wdr_ood_and_npz_d4rl_minari_interop(self) -> None:
        rng = np.random.default_rng(11)
        n = 80
        d4rl_dict = {
            "observations": rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float32),
            "actions": rng.uniform(-0.3, 0.3, size=(n, 1)).astype(np.float32),
            "rewards": np.full(n, 1.0, dtype=np.float32),
            "terminals": np.array([i % 10 == 9 for i in range(n)], dtype=np.float32),
            "timeouts": np.zeros(n, dtype=np.float32),
        }
        ds = OfflineTransitionDataset.from_d4rl(d4rl_dict, action_low=[-1.0], action_high=[1.0])
        self.assertEqual(len(ds), n)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = ds.save(Path(tmp) / "offline_ds.npz")
            ds_reloaded = OfflineTransitionDataset.load(npz_path)
            self.assertEqual(len(ds_reloaded), n)
            self.assertEqual(ds_reloaded.obs.shape, (n, 3))

        # Mock Minari dataset episode iterator
        ep_mock = SimpleNamespace(
            observations=rng.normal(size=(11, 3)).astype(np.float32),
            actions=rng.integers(0, 2, size=(10,), dtype=np.int64),
            rewards=np.ones(10, dtype=np.float32),
            terminations=np.array([0] * 9 + [1], dtype=np.float32),
            truncations=np.zeros(10, dtype=np.float32),
        )
        ds_minari = OfflineTransitionDataset.from_minari([ep_mock, ep_mock])
        self.assertEqual(len(ds_minari), 20)
        self.assertTrue(ds_minari.is_discrete)

        # WDR + Propensity OOD audit catches extreme OOD continuous policy (a = 10.0 vs logged [-0.3, 0.3])
        extreme_ood_policy = lambda _o, _i: np.array([10.0], dtype=np.float32)
        prop = fit_behavior_propensity(ds, num_steps=40, seed=42)
        wdr = evaluate_offline_wdr(ds, extreme_ood_policy, num_fqe_steps=20, seed=42, propensity=prop)
        self.assertIn("wdr_lcb_95", wdr)
        self.assertIn("ess_fraction", wdr)
        ope = evaluate_offline_ope(ds, extreme_ood_policy, fqe_steps=20, seed=42)
        self.assertGreater(ope["ood_audit"]["ood_zscore"], 4.5)

        bad_off = [
            TrainResult(
                algo_id="cql",
                seed=s,
                total_timesteps=50,
                elapsed_seconds=0.1,
                policy_fn=extreme_ood_policy,
                model=None,
                config={},
                train_diagnostics={
                    "ope_wdr_return": -20.0,
                    "ope_fqe_value": -20.0,
                    "ope_hcope_lcb_95": -25.0,
                    "ope_behavior_return": 9.0,
                    "ope_ood_zscore": ope["ood_audit"]["ood_zscore"],
                },
            )
            for s in (0, 1, 2)
        ]
        off_audit = audit_drl_rigor(bad_off, min_seeds=3)
        self.assertIn("offline_ood_action_extrapolation", off_audit.red_flags)
        self.assertIn("offline_ope_below_behavior_floor", off_audit.red_flags)

    def test_moat4_dict_marl_sequence_probes_and_first_class_marl(self) -> None:
        # 1. Dict observation feature-key attribution in Future-Leakage Probe
        dict_probe = run_mdp_probes(_DictLookaheadLeakEnv, horizon_steps=100, n_permutations=15, seed=0)
        self.assertFalse(dict_probe.ok)
        self.assertTrue(dict_probe.future_leakage_suspected)
        self.assertTrue(any("orderbook" in lbl for lbl in dict_probe.leaked_features))

        # 2. MARL probes catch lookahead leak cleanly while clean MARL passes
        marl_clean = run_marl_probes(_MaskedLeakedMARLEnv(leak_future=False), horizon_steps=60, seed=0)
        self.assertTrue(marl_clean.ok, marl_clean.errors)
        marl_leaked = run_marl_probes(_MaskedLeakedMARLEnv(leak_future=True), horizon_steps=60, seed=0)
        self.assertFalse(marl_leaked.ok)
        self.assertTrue(marl_leaked.future_leakage_suspected)

        # 3. Sequence probes catch constant-repetition verifier exploit
        bad_seq_task = SequenceTaskEnv(
            vocab_size=10,
            prompt_len=4,
            max_response_len=6,
            score_sequence_fn=lambda _p, r: (1.0 if np.all(r == r[0]) else 0.0, {}),
        )
        seq_probe = run_sequence_probes(bad_seq_task, num_prompts=8, seed=0)
        self.assertTrue(any("repetition" in w for w in seq_probe.warnings))

        # 4. First-class MARL: action_mask + unshared MAPPO + ValueNorm + QMIX/VDN masked Bellman + MARLPolicyBundle
        res_mappo = train_mappo(
            lambda: _MaskedLeakedMARLEnv(leak_future=False),
            config=MAPPOConfig(total_timesteps=32, n_steps=16, share_parameters=False, normalize_value=True, eval_episodes=2, seed=0),
        )
        res_qmix = train_qmix(
            lambda: _MaskedLeakedMARLEnv(leak_future=False),
            config=QMIXConfig(total_timesteps=40, learning_starts=8, batch_size=8, eval_episodes=2, seed=0),
        )
        res_vdn = train_vdn(
            lambda: _MaskedLeakedMARLEnv(leak_future=False),
            config=VDNConfig(total_timesteps=40, learning_starts=8, batch_size=8, eval_episodes=2, seed=0),
        )
        self.assertIn("value_normalization", res_mappo.optimizations_used)
        self.assertIn("action_masking", res_mappo.optimizations_used)
        for res_m in (res_mappo, res_qmix, res_vdn):
            self.assertIsNotNone(res_m.policy_bundle)
            self.assertIsNotNone(res_m.eval_stats)

        with tempfile.TemporaryDirectory() as tmp:
            mappo_p = Path(tmp) / "mappo_bundle.pt"
            res_mappo.save_policy(mappo_p)
            reloaded_m = load_policy(mappo_p, allow_legacy_pickle=False)
            obs_d, info_d = _MaskedLeakedMARLEnv().reset(seed=0)
            acts_d = reloaded_m.predict(obs_d, info_d)
            self.assertNotEqual(acts_d["a0"], 2)
            self.assertNotEqual(acts_d["a1"], 2)

    def test_moat5_safe_weights_only_torchscript_export_dossier_sarif_and_baseline_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Train PPO with obs normalization so fused export embeds obs_rms + actor + bounds/mask!
            res = train_ppo(
                lambda: gym.make("CartPole-v1"),
                config=PPOConfig(total_timesteps=256, n_steps=128, normalize_obs=True, eval_episodes=2, seed=0),
            )
            bundle_path = root / "ppo_bundle.pt"
            res.save_policy(bundle_path)

            # Strictly weights_only=True must succeed (allow_legacy_pickle=False)
            reloaded = load_policy(bundle_path, allow_legacy_pickle=False)
            self.assertIn(int(reloaded.predict(np.zeros(4, dtype=np.float32))), (0, 1))

            # Fused TorchScript export via CLI + parity check
            deploy_dir = root / "deploy"
            rc_exp = cli_main(["export", "--policy", str(bundle_path), "--out", str(deploy_dir), "--formats", "torchscript", "--include-action-mask"])
            self.assertEqual(rc_exp, 0)
            manifest = json.loads((deploy_dir / "deployment_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["passed"])
            self.assertTrue(manifest["parity_passed"])
            self.assertEqual(manifest["max_abs_diff"], 0.0)
            self.assertTrue((deploy_dir / "policy_fused.ts.pt").exists())

            # Conformity dossier + HMAC tamper verification + SARIF + Baseline PR Regression Gate
            out_dir = root / "outputs"
            out_dir.mkdir()
            (out_dir / "dummy_report.json").write_text('{"ok": true}\n', encoding="utf-8")
            verdict_good = {
                "passed": True,
                "stage_failed": None,
                "algorithms": {"ppo": {"seed_stats": {"iqm": 420.0}, "audit_passed": True, "red_flags": []}},
            }
            sarif_p = export_drl_sarif(
                {"errors": [], "warnings": [], "algorithms": {"ppo": {"red_flags": ["policy_entropy_collapse"]}}},
                out_dir / "drl_audit.sarif.json",
            )
            self.assertTrue(sarif_p.exists())
            sarif_data = json.loads(sarif_p.read_text(encoding="utf-8"))
            self.assertEqual(sarif_data["version"], "2.1.0")
            self.assertEqual(len(sarif_data["runs"][0]["results"]), 1)

            dossier, dossier_path = build_drl_dossier(out_dir, verdict=verdict_good, signing_key="secret-k1")
            self.assertIsNotNone(dossier.hmac_sha256)
            ok_int, errs_int = verify_drl_dossier_integrity(dossier_path, signing_key="secret-k1")
            self.assertTrue(ok_int, errs_int)

            # Tamper artifact -> integrity check MUST fail
            (out_dir / "dummy_report.json").write_text('{"ok": false}\n', encoding="utf-8")
            ok_tamper, errs_tamper = verify_drl_dossier_integrity(dossier_path, signing_key="secret-k1")
            self.assertFalse(ok_tamper)
            self.assertTrue(any("SHA-256" in e for e in errs_tamper))

            # PR baseline regression comparator
            verdict_regressed = {
                "passed": True,
                "algorithms": {"ppo": {"seed_stats": {"iqm": 310.0}, "audit_passed": True, "red_flags": []}},
            }
            cmp = compare_drl_verdicts(verdict_regressed, verdict_good, max_iqm_drop_ratio=0.05)
            self.assertTrue(cmp["regression_detected"])


if __name__ == "__main__":
    unittest.main()
