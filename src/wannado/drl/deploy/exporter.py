"""Fused preprocessing + policy + bounds/mask TorchScript & ONNX exporter with numerical parity & latency checks."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from wannado.drl.core.checkpoint import PolicyBundle, load_policy
from wannado.drl.core.networks import mask_action_scores
from wannado.drl.core.utils import eval_mode


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class _FusedDeployCore(nn.Module):
    """Fuses obs_rms standardization, feature extraction, actor head, and bounds/masks."""

    obs_mean: torch.Tensor
    obs_inv_std: torch.Tensor
    action_low: torch.Tensor
    action_high: torch.Tensor

    def __init__(self, bundle: PolicyBundle, *, include_action_mask: bool = False) -> None:
        super().__init__()
        self.bundle_kind = bundle.policy_kind
        self.is_discrete = bool(bundle.action_meta.get("is_discrete", False))
        nvec = bundle.action_meta.get("action_nvec")
        self.is_multi_discrete = nvec is not None
        self.nvec: tuple[int, ...] = tuple(int(v) for v in nvec) if nvec is not None else ()
        self.include_action_mask = bool(include_action_mask and (self.is_discrete or self.is_multi_discrete))
        self.model = bundle.model
        self.model.eval()

        obs_shape = bundle.obs_spec.shape
        has_norm = bundle.obs_rms is not None and bundle.obs_rms.single is not None
        self.has_obs_norm = bool(has_norm)
        if has_norm and bundle.obs_rms is not None and bundle.obs_rms.single is not None:
            mean_np = np.asarray(bundle.obs_rms.single.mean, dtype=np.float32)
            var_np = np.asarray(bundle.obs_rms.single.var, dtype=np.float32)
            inv_std_np = 1.0 / np.sqrt(var_np + 1e-8)
            self._obs_clip = float(bundle.obs_rms.clip)
        else:
            mean_np = np.zeros(obs_shape, dtype=np.float32)
            inv_std_np = np.ones(obs_shape, dtype=np.float32)
            self._obs_clip = 10.0

        self.register_buffer("obs_mean", torch.as_tensor(mean_np, dtype=torch.float32))
        self.register_buffer("obs_inv_std", torch.as_tensor(inv_std_np, dtype=torch.float32))

        lo_raw = bundle.action_meta.get("action_low")
        hi_raw = bundle.action_meta.get("action_high")
        if not self.is_discrete and not self.is_multi_discrete and lo_raw is not None and hi_raw is not None:
            lo_np = np.asarray(lo_raw, dtype=np.float32).reshape(-1)
            hi_np = np.asarray(hi_raw, dtype=np.float32).reshape(-1)
            self.has_finite_bounds = bool(np.any(np.isfinite(lo_np)) or np.any(np.isfinite(hi_np)))
        else:
            lo_np = np.zeros((1,), dtype=np.float32)
            hi_np = np.zeros((1,), dtype=np.float32)
            self.has_finite_bounds = False
        self.register_buffer("action_low", torch.as_tensor(lo_np, dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(hi_np, dtype=torch.float32))

    def _preprocess(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.to(torch.float32)
        if self.has_obs_norm:
            x = torch.clamp((x - self.obs_mean) * self.obs_inv_std, -self._obs_clip, self._obs_clip)
        return x

    def _forward_logits_or_action(self, obs: torch.Tensor) -> torch.Tensor:
        x = self._preprocess(obs)
        if self.bundle_kind == "actor_critic":
            if self.is_discrete:
                feat = self.model.features_extractor(x)  # type: ignore[operator]
                return self.model.actor(feat)  # type: ignore[operator]
            if self.is_multi_discrete:
                feat = self.model.features_extractor(x)  # type: ignore[operator]
                return self.model.actor(feat)  # type: ignore[operator]
            mean = self.model.actor_mean(self.model.features_extractor(x))  # type: ignore[operator]
            scale = cast(torch.Tensor, self.model.action_scale)
            bias = cast(torch.Tensor, self.model.action_bias)
            return bias + scale * mean

        if self.bundle_kind in ("q_network", "discrete_policy"):
            return self.model(x)
        if self.bundle_kind == "c51_q":
            return self.model.get_q_values(x)  # type: ignore[operator]
        if self.bundle_kind == "squashed_actor":
            mean, _ = self.model(x)
            act_scale = cast(torch.Tensor, self.model.action_scale)
            act_bias = cast(torch.Tensor, self.model.action_bias)
            return torch.tanh(mean) * act_scale + act_bias
        if self.bundle_kind in ("deterministic_actor", "gaussian_actor"):
            return self.model(x)
        raise ValueError(f"Unsupported policy_kind for fused deployment export: {self.bundle_kind!r}")

    def forward_unmasked(self, obs: torch.Tensor) -> torch.Tensor:
        out = self._forward_logits_or_action(obs)
        if self.is_discrete:
            return torch.argmax(out, dim=-1)
        if self.is_multi_discrete:
            chunks = torch.split(out, list(self.nvec), dim=-1)
            return torch.stack([torch.argmax(c, dim=-1) for c in chunks], dim=-1)
        if self.has_finite_bounds:
            out = torch.clamp(out, self.action_low, self.action_high)
        return out

    def forward_masked(self, obs: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        out = self._forward_logits_or_action(obs)
        if self.is_discrete or self.is_multi_discrete:
            m = action_mask.to(torch.bool)
            if self.bundle_kind in ("q_network", "c51_q", "discrete_policy"):
                m = m | ~m.any(dim=-1, keepdim=True)
                out = out.masked_fill(~m, float("-inf"))
            else:
                out = mask_action_scores(out, m, self.nvec)
        if self.is_discrete:
            return torch.argmax(out, dim=-1)
        chunks = torch.split(out, list(self.nvec), dim=-1)
        return torch.stack([torch.argmax(c, dim=-1) for c in chunks], dim=-1)


class FusedPolicyDeployModule(nn.Module):
    """Single-argument TorchScript/ONNX-traceable module ``forward(obs) -> deterministic_action``."""

    def __init__(self, bundle: PolicyBundle) -> None:
        super().__init__()
        self.core = _FusedDeployCore(bundle, include_action_mask=False)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.core.forward_unmasked(obs)


class FusedMaskedPolicyDeployModule(nn.Module):
    """Two-argument TorchScript/ONNX-traceable module ``forward(obs, action_mask) -> deterministic_action``."""

    def __init__(self, bundle: PolicyBundle) -> None:
        super().__init__()
        self.core = _FusedDeployCore(bundle, include_action_mask=True)

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        return self.core.forward_masked(obs, action_mask)


@dataclass
class DeploymentExportReport:
    """Verification & latency benchmark card for exported standalone inference artifacts."""

    passed: bool
    algo_id: str
    policy_kind: str
    obs_kind: str
    obs_shape: tuple[int, ...]
    formats_exported: list[str] = field(default_factory=list)
    skipped_formats: dict[str, str] = field(default_factory=dict)
    torchscript_path: str | None = None
    onnx_path: str | None = None
    manifest_path: str | None = None
    parity_passed: bool = True
    max_abs_diff: float = 0.0
    latency_p50_us: float = 0.0
    latency_p95_us: float = 0.0
    latency_p99_us: float = 0.0
    file_sha256: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_policy_deployment(
    policy_or_path: PolicyBundle | str | Path,
    out_dir: str | Path,
    *,
    formats: Sequence[str] = ("torchscript", "onnx"),
    include_action_mask: bool = False,
    num_parity_samples: int = 32,
    latency_iters: int = 200,
    max_abs_tol: float = 1e-5,
    strict_onnx: bool = False,
    device: str = "cpu",
    seed: int = 42,
) -> DeploymentExportReport:
    """Export a fused self-contained policy (obs_rms + network + action bounds/mask) to TorchScript / ONNX."""
    resolved = load_policy(policy_or_path, device=device) if isinstance(policy_or_path, (str, Path)) else policy_or_path
    if not isinstance(resolved, PolicyBundle):
        raise TypeError(
            f"export_policy_deployment currently requires a single-agent PolicyBundle, got {type(resolved).__name__}."
        )
    if resolved.obs_spec.kind not in ("vector", "image"):
        raise ValueError(
            f"Fused TorchScript/ONNX export supports 'vector' and 'image' obs_spec kinds, got {resolved.obs_spec.kind!r}."
        )
    if resolved.policy_kind == "gru_actor_critic":
        raise ValueError("Recurrent GRU policies carry stateful hidden buffers; pass non-recurrent PolicyBundle.")

    dev = torch.device(device)
    if isinstance(policy_or_path, PolicyBundle):
        resolved = copy.deepcopy(resolved)
    resolved.device = dev
    resolved.model.to(dev)
    if resolved.obs_rms is not None:
        resolved.obs_rms.freeze(True)

    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    obs_shape = resolved.obs_spec.shape
    ex_dtype = torch.uint8 if resolved.obs_spec.dtype == "uint8" else torch.float32
    ex_obs = torch.zeros((1, *obs_shape), dtype=ex_dtype, device=dev)

    need_mask = bool(include_action_mask and (resolved.action_meta.get("is_discrete") or resolved.action_meta.get("action_nvec")))
    deploy_mod: nn.Module = FusedMaskedPolicyDeployModule(resolved).to(dev) if need_mask else FusedPolicyDeployModule(resolved).to(dev)
    deploy_mod.eval()

    if need_mask:
        ex_mask = torch.ones((1, int(resolved.action_meta["action_dim"])), dtype=torch.bool, device=dev)
        ex_inputs: Any = (ex_obs, ex_mask)
    else:
        ex_inputs = (ex_obs,)

    req_formats = {str(f).lower() for f in formats}
    exported: list[str] = []
    skipped: dict[str, str] = {}
    sha_map: dict[str, str] = {}
    warnings: list[str] = []
    ts_path_str: str | None = None
    onnx_path_str: str | None = None
    traced_mod: Any = None
    parity_passed = False
    max_diff = 0.0
    p50_us = 0.0
    p95_us = 0.0
    p99_us = 0.0

    def parity_error(run: Callable[[tuple[torch.Tensor, ...]], np.ndarray]) -> float:
        rng = np.random.default_rng(seed)
        diffs: list[float] = []
        for _ in range(max(1, int(num_parity_samples))):
            if resolved.obs_spec.dtype == "uint8":
                sample_obs = rng.integers(0, 256, size=obs_shape, dtype=np.uint8)
            else:
                sample_obs = rng.normal(0.0, 1.5, size=obs_shape).astype(np.float32)
            sample_t = torch.as_tensor(sample_obs, dtype=ex_dtype, device=dev).unsqueeze(0)
            if need_mask:
                mask_np = np.ones((int(resolved.action_meta["action_dim"]),), dtype=np.bool_)
                if mask_np.size >= 2:
                    mask_np[int(rng.integers(0, mask_np.size))] = False
                ref_act = np.asarray(resolved.predict(sample_obs, {"action_mask": mask_np}, deterministic=True), dtype=np.float64)
                actual = run((sample_t, torch.as_tensor(mask_np, dtype=torch.bool, device=dev).unsqueeze(0)))
            else:
                ref_act = np.asarray(resolved.predict(sample_obs, {}, deterministic=True), dtype=np.float64)
                actual = run((sample_t,))
            diffs.append(float(np.max(np.abs(actual.squeeze(0).astype(np.float64) - ref_act))))
        return float(np.max(diffs))


    with eval_mode(deploy_mod):
        if "torchscript" in req_formats:
            traced_mod = torch.jit.trace(deploy_mod, ex_inputs)
            ts_path = root / "policy_fused.ts.pt"
            torch.jit.save(traced_mod, str(ts_path))
            ts_path_str = str(ts_path)
            exported.append("torchscript")
            sha_map["policy_fused.ts.pt"] = _file_sha256(ts_path)

            reloaded = torch.jit.load(str(ts_path), map_location=dev)
            reloaded.eval()
            max_diff = parity_error(lambda inputs: reloaded(*inputs).detach().cpu().numpy())
            parity_passed = bool(max_diff <= float(max_abs_tol))

            # Warmup + single-sample inference latency benchmark
            for _ in range(10):
                _ = reloaded(*ex_inputs)
            lat_us: list[float] = []
            for _ in range(max(20, int(latency_iters))):
                t0 = time.perf_counter()
                _ = reloaded(*ex_inputs)
                lat_us.append((time.perf_counter() - t0) * 1e6)
            lat_arr = np.asarray(lat_us, dtype=np.float64)
            p50_us = float(np.percentile(lat_arr, 50))
            p95_us = float(np.percentile(lat_arr, 95))
            p99_us = float(np.percentile(lat_arr, 99))

        if "onnx" in req_formats:
            has_onnx = importlib.util.find_spec("onnx") is not None
            if not has_onnx:
                msg = "onnx package not installed (install optional `onnx` to enable ONNX export)"
                skipped["onnx"] = msg
                warnings.append(msg)
                if strict_onnx:
                    raise ImportError(msg)
            else:
                onnx_path = root / "policy_fused.onnx"
                input_names = ["obs", "action_mask"] if need_mask else ["obs"]
                try:
                    torch.onnx.export(
                        deploy_mod,
                        ex_inputs,
                        str(onnx_path),
                        input_names=input_names,
                        output_names=["action"],
                        dynamic_axes={name: {0: "batch"} for name in [*input_names, "action"]},
                        dynamo=False,
                    )
                    from onnx.reference import ReferenceEvaluator

                    evaluator = ReferenceEvaluator(str(onnx_path))
                    def run_onnx(inputs: tuple[torch.Tensor, ...]) -> np.ndarray:
                        feeds = {name: tensor.detach().cpu().numpy() for name, tensor in zip(input_names, inputs, strict=True)}
                        return evaluator.run(["action"], feeds)[0]

                    onnx_diff = parity_error(run_onnx)
                    max_diff = float(np.maximum(max_diff, onnx_diff))
                    parity_passed = bool(max_diff <= float(max_abs_tol))
                    onnx_path_str = str(onnx_path)
                    exported.append("onnx")
                    sha_map["policy_fused.onnx"] = _file_sha256(onnx_path)
                except Exception as exc:
                    if strict_onnx:
                        raise
                    skipped["onnx"] = f"onnx_export_failed: {exc}"
                    warnings.append(f"ONNX export skipped: {exc}")

    manifest_path = root / "deployment_manifest.json"
    passed = len(exported) > 0 and parity_passed
    rep = DeploymentExportReport(
        passed=passed,
        algo_id=resolved.algo_id,
        policy_kind=resolved.policy_kind,
        obs_kind=resolved.obs_spec.kind,
        obs_shape=obs_shape,
        formats_exported=exported,
        skipped_formats=skipped,
        torchscript_path=ts_path_str,
        onnx_path=onnx_path_str,
        manifest_path=str(manifest_path),
        parity_passed=parity_passed,
        max_abs_diff=round(float(max_diff), 8),
        latency_p50_us=round(float(p50_us), 2),
        latency_p95_us=round(float(p95_us), 2),
        latency_p99_us=round(float(p99_us), 2),
        file_sha256=sha_map,
        warnings=warnings,
    )
    manifest_path.write_text(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rep
