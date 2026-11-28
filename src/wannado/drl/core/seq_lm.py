"""Production sequence LM adapters, zero-copy LoRA wrappers, KV-cache generation, and SequencePolicyBundle."""

from __future__ import annotations

import copy
import inspect
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from wannado.drl.core.networks import AutoregressiveSeqPolicy
from wannado.drl.core.utils import eval_mode, resolve_device


def _sanitize_for_weights_only(obj: Any) -> Any:
    """Convert NumPy / Path objects recursively into pure Python primitives + torch.Tensors."""
    if obj is None or isinstance(obj, (bool, int, float, str, torch.Tensor)):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_weights_only(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_weights_only(v) for v in obj]
    return str(obj)


class LoRALinear(nn.Module):
    """Low-Rank Adaptation (Hu et al., ICLR 2022) drop-in replacement around a frozen nn.Linear."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int = 4,
        alpha: float = 8.0,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self._adapter_disabled = False

        dev = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(self.rank, base_layer.in_features, device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base_layer.out_features, self.rank, device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self._adapter_disabled:
            return out
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return out + delta


class LoRAPolicyWrapper(nn.Module):
    """Wraps any sequence policy nn.Module with frozen base weights and toggleable LoRA adapters."""

    def __init__(self, backbone: nn.Module, lora_layers: list[LoRALinear]) -> None:
        super().__init__()
        self.backbone = backbone
        self._lora_layers = lora_layers

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        """Temporarily disable LoRA residuals so base model acts as zero-copy reference policy."""
        prev = [layer._adapter_disabled for layer in self._lora_layers]
        for layer in self._lora_layers:
            layer._adapter_disabled = True
        try:
            yield
        finally:
            for layer, was_disabled in zip(self._lora_layers, prev, strict=False):
                layer._adapter_disabled = was_disabled

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.backbone(*args, **kwargs)


def inject_lora_adapters(
    model: nn.Module,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    target_names: tuple[str, ...] = (),
) -> LoRAPolicyWrapper:
    """Freeze ``model`` base parameters and inject trainable ``LoRALinear`` layers with ``disable_adapter()``."""
    for p in model.parameters():
        p.requires_grad_(False)

    lora_layers: list[LoRALinear] = []

    def _replace_recursive(parent: nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, LoRALinear):
                lora_layers.append(child)
                continue
            if isinstance(child, nn.Linear):
                matches = True if not target_names else any(t in full_name or t in name for t in target_names)
                if matches:
                    wrapped = LoRALinear(child, rank=rank, alpha=alpha)
                    setattr(parent, name, wrapped)
                    lora_layers.append(wrapped)
                    continue
            _replace_recursive(child, full_name)

    _replace_recursive(model)
    if not lora_layers:
        raise ValueError(f"No nn.Linear layers matched target_names={target_names!r} for LoRA injection.")
    return LoRAPolicyWrapper(model, lora_layers)


class CausalLMPolicyAdapter(nn.Module):
    """Protocol adapter bridging HuggingFace/CausalLM/LoRA models and ``AutoregressiveSeqPolicy`` into RL loops."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        pad_token_id: int | None = None,
        eos_token_id: int | None = None,
        use_kv_cache: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.use_kv_cache = bool(use_kv_cache)

        core = backbone.backbone if isinstance(backbone, LoRAPolicyWrapper) else backbone
        self._is_native_seq = isinstance(core, AutoregressiveSeqPolicy)
        self._fwd_params: set[str] = set()
        if not self._is_native_seq:
            try:
                sig = inspect.signature(core.forward)
                self._fwd_params = set(sig.parameters.keys())
            except (TypeError, ValueError):
                self._fwd_params = {"input_ids"}
        self._supports_past = (
            self.use_kv_cache
            and not self._is_native_seq
            and "past_key_values" in self._fwd_params
            and "use_cache" in self._fwd_params
        )
        self._accepts_attn_mask = "attention_mask" in self._fwd_params

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        """Forward ``disable_adapter()`` to PEFT / ``LoRAPolicyWrapper`` backbones when present."""
        hook = getattr(self.backbone, "disable_adapter", None)
        if callable(hook):
            with hook():
                yield
        else:
            yield

    @staticmethod
    def _unpack_logits_and_kv(out: Any) -> tuple[torch.Tensor, Any]:
        if isinstance(out, torch.Tensor):
            return out, None
        if hasattr(out, "logits"):
            return out.logits, getattr(out, "past_key_values", None)
        if isinstance(out, tuple) and len(out) >= 1:
            kv = out[1] if len(out) >= 2 else None
            return out[0], kv
        raise TypeError(f"Unsupported CausalLM forward output type: {type(out).__name__}")

    def _call_backbone(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        if self._is_native_seq:
            core = self.backbone.backbone if isinstance(self.backbone, LoRAPolicyWrapper) else self.backbone
            return core.forward_logits(input_ids), None  # type: ignore[operator]

        kwargs: dict[str, Any] = {}
        if self._accepts_attn_mask and attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if self._supports_past and use_cache:
            kwargs["use_cache"] = True
            if past_key_values is not None:
                kwargs["past_key_values"] = past_key_values
        # Draw and rescore actions under the same policy (dropout off, gradients available).
        with eval_mode(self.backbone):
            out = self.backbone(input_ids, **kwargs)
        return self._unpack_logits_and_kv(out)

    def _build_attn_mask(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        if self.pad_token_id is None:
            return None
        return (input_ids != int(self.pad_token_id)).to(torch.long)

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        attn_mask = self._build_attn_mask(input_ids)
        logits, _ = self._call_backbone(input_ids, attention_mask=attn_mask, use_cache=False)
        return logits

    @torch.no_grad()
    def generate(
        self,
        prompts: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        deterministic: bool = False,
        eos_token_id: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate responses with optional KV-caching and early EOS stopping."""
        eos_id = self.eos_token_id if eos_token_id is None else eos_token_id
        fill_id = int(self.pad_token_id) if self.pad_token_id is not None else (int(eos_id) if eos_id is not None else 0)
        cur = prompts
        attn = self._build_attn_mask(cur)
        past_kv: Any = None
        finished = torch.zeros(prompts.shape[0], device=prompts.device, dtype=torch.bool)
        gen_tokens: list[torch.Tensor] = []
        gen_logprobs: list[torch.Tensor] = []

        for step_idx in range(max_new_tokens):
            if step_idx == 0 or not self._supports_past or past_kv is None:
                logits_seq, past_kv = self._call_backbone(cur, attention_mask=attn, use_cache=self._supports_past)
            else:
                logits_seq, past_kv = self._call_backbone(
                    cur[:, -1:],
                    attention_mask=attn,
                    past_key_values=past_kv,
                    use_cache=True,
                )
            next_logits = AutoregressiveSeqPolicy.last_prompt_logits(logits_seq, attn) if step_idx == 0 else logits_seq[:, -1]
            logits = next_logits / max(float(temperature), 1e-4)
            dist = Categorical(logits=logits)
            tok = logits.argmax(dim=-1) if deterministic else dist.sample()
            lp = dist.log_prob(tok)

            if eos_id is not None:
                tok = torch.where(finished, torch.full_like(tok, fill_id), tok)
                lp = torch.where(finished, torch.zeros_like(lp), lp)
                finished = finished | (tok == int(eos_id))

            gen_tokens.append(tok.unsqueeze(1))
            gen_logprobs.append(lp.unsqueeze(1))
            cur = torch.cat([cur, tok.unsqueeze(1)], dim=1)
            if attn is not None:
                attn = torch.cat([attn, (~finished).to(torch.long).unsqueeze(1)], dim=1)

        return torch.cat(gen_tokens, dim=1), torch.cat(gen_logprobs, dim=1)

    def sequence_logprobs_and_entropy(
        self,
        prompts: torch.Tensor,
        responses: torch.Tensor,
        *,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute token-level log-probs and entropies on ``responses`` given ``prompts``."""
        full_seq = torch.cat([prompts, responses], dim=1)
        inputs = full_seq[:, :-1]
        prompt_mask = self._build_attn_mask(prompts)
        attention_mask = None
        if prompt_mask is not None:
            attention_mask = torch.cat([prompt_mask, torch.ones_like(responses[:, :-1])], dim=1)
        logits, _ = self._call_backbone(inputs, attention_mask=attention_mask)
        first = AutoregressiveSeqPolicy.last_prompt_logits(logits[:, :prompts.shape[1]], prompt_mask)
        resp_logits = torch.cat([first[:, None], logits[:, prompts.shape[1]:]], dim=1) / max(float(temperature), 1e-4)
        dist = Categorical(logits=resp_logits)
        return dist.log_prob(responses), dist.entropy()


def wrap_sequence_policy(
    policy: Any,
    *,
    pad_token_id: int | None = None,
    eos_token_id: int | None = None,
) -> Any:
    """Wrap arbitrary HF/LoRA CausalLM into ``CausalLMPolicyAdapter`` while passing native adapters through."""
    if isinstance(policy, AutoregressiveSeqPolicy) and eos_token_id is not None:
        policy.eos_token_id = int(eos_token_id)
    if hasattr(policy, "sequence_logprobs_and_entropy") and hasattr(policy, "generate") and hasattr(policy, "forward_logits"):
        return policy
    if isinstance(policy, nn.Module):
        return CausalLMPolicyAdapter(policy, pad_token_id=pad_token_id, eos_token_id=eos_token_id)
    raise TypeError(
        f"Unsupported sequence policy type '{type(policy).__name__}'. "
        "Expected AutoregressiveSeqPolicy, CausalLMPolicyAdapter, LoRAPolicyWrapper, or CausalLM nn.Module."
    )


def build_ref_logprob_fn(
    model: nn.Module,
    ref_model: nn.Module | None = None,
) -> Callable[[torch.Tensor, torch.Tensor, float], tuple[torch.Tensor, torch.Tensor]]:
    """Return reference-policy evaluator using zero-copy ``disable_adapter()`` when LoRA is present."""
    if ref_model is not None:
        frozen_ref = ref_model
        frozen_ref.eval()
        for p in frozen_ref.parameters():
            p.requires_grad_(False)

        def _explicit_ref(prompts_t: torch.Tensor, resps_t: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.no_grad():
                return frozen_ref.sequence_logprobs_and_entropy(prompts_t, resps_t, temperature=temperature)  # type: ignore[operator]

        return _explicit_ref

    adapter_owner = model.backbone if isinstance(model, CausalLMPolicyAdapter) else model
    ctx_fn = getattr(adapter_owner, "disable_adapter", None)
    if callable(ctx_fn):

        def _lora_zero_copy_ref(prompts_t: torch.Tensor, resps_t: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
            with eval_mode(model), ctx_fn(), torch.no_grad():  # type: ignore[misc]
                return model.sequence_logprobs_and_entropy(prompts_t, resps_t, temperature=temperature)  # type: ignore[operator]

        return _lora_zero_copy_ref

    copied_ref = copy.deepcopy(model)
    copied_ref.eval()
    for p in copied_ref.parameters():
        p.requires_grad_(False)

    def _deepcopy_ref(prompts_t: torch.Tensor, resps_t: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            return copied_ref.sequence_logprobs_and_entropy(prompts_t, resps_t, temperature=temperature)  # type: ignore[operator]

    return _deepcopy_ref


class SequencePolicyBundle:
    """Self-contained ``weights_only=True`` safe bundle for trained ``AutoregressiveSeqPolicy`` models."""

    def __init__(
        self,
        *,
        algo_id: str,
        model: nn.Module,
        vocab_size: int,
        prompt_len: int,
        max_response_len: int,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        embed_dim: int = 48,
        hidden_dim: int = 64,
        max_seq_len: int = 128,
        num_layers: int = 1,
        config: dict[str, Any] | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.algo_id = str(algo_id)
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.vocab_size = int(vocab_size)
        self.prompt_len = int(prompt_len)
        self.max_response_len = int(max_response_len)
        self.eos_token_id = int(eos_token_id) if eos_token_id is not None else None
        if isinstance(model, AutoregressiveSeqPolicy):
            model.eos_token_id = self.eos_token_id
        self.pad_token_id = int(pad_token_id) if pad_token_id is not None else None
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_seq_len = int(max_seq_len)
        self.num_layers = int(num_layers)
        self.config = dict(config or {})

    def predict(self, prompts_in: np.ndarray, *, deterministic: bool = True, temperature: float = 1.0) -> np.ndarray:
        arr = np.asarray(prompts_in, dtype=np.int64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        p_t = torch.as_tensor(arr, device=self.device, dtype=torch.long)
        with eval_mode(self.model), torch.no_grad():
            resp, _ = self.model.generate(  # type: ignore[operator]
                p_t,
                self.max_response_len,
                temperature=temperature,
                deterministic=deterministic,
            )
        out = resp.cpu().numpy()
        return out[0] if single else out

    def __call__(self, prompts_in: np.ndarray, _info: Any = None) -> np.ndarray:
        return self.predict(prompts_in, deterministic=True)

    def state_payload(self) -> dict[str, Any]:
        return _sanitize_for_weights_only(
            {
                "format": "wannado_drl_seq_bundle_v1",
                "algo_id": self.algo_id,
                "vocab_size": self.vocab_size,
                "prompt_len": self.prompt_len,
                "max_response_len": self.max_response_len,
                "eos_token_id": self.eos_token_id,
                "pad_token_id": self.pad_token_id,
                "embed_dim": self.embed_dim,
                "hidden_dim": self.hidden_dim,
                "max_seq_len": self.max_seq_len,
                "num_layers": self.num_layers,
                "policy_state_dict": self.model.state_dict(),
                "config": dict(self.config),
            }
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp")
        torch.save(self.state_payload(), tmp)
        tmp.replace(target)
        return target

    @classmethod
    def from_payload(cls, payload: dict[str, Any], device: str | torch.device = "auto") -> SequencePolicyBundle:
        dev = resolve_device(device)
        net = AutoregressiveSeqPolicy(
            vocab_size=int(payload["vocab_size"]),
            embed_dim=int(payload.get("embed_dim", 48)),
            hidden_dim=int(payload.get("hidden_dim", 64)),
            max_seq_len=int(payload.get("max_seq_len", 128)),
            num_layers=int(payload.get("num_layers", 1)),
            pad_token_id=payload.get("pad_token_id"),
        ).to(dev)
        net.load_state_dict(payload["policy_state_dict"])
        net.eval()
        return cls(
            algo_id=str(payload["algo_id"]),
            model=net,
            vocab_size=int(payload["vocab_size"]),
            prompt_len=int(payload.get("prompt_len", 6)),
            max_response_len=int(payload.get("max_response_len", 6)),
            eos_token_id=payload.get("eos_token_id"),
            pad_token_id=payload.get("pad_token_id"),
            embed_dim=int(payload.get("embed_dim", 48)),
            hidden_dim=int(payload.get("hidden_dim", 64)),
            max_seq_len=int(payload.get("max_seq_len", 128)),
            num_layers=int(payload.get("num_layers", 1)),
            config=payload.get("config"),
            device=dev,
        )
