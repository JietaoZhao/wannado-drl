"""Portable frozen statistics for existing policies evaluated on vector observations."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FrozenNormalization:
    mean: np.ndarray
    var: np.ndarray
    epsilon: float
    clip_obs: float
    training: bool = False

    @property
    def obs_rms(self) -> FrozenNormalization:
        return self

    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        values = np.asarray(obs)
        if values.shape != self.mean.shape:
            raise ValueError(f"Expected observation shape {self.mean.shape}, got {values.shape}.")
        z = (values - self.mean) / np.sqrt(self.var + self.epsilon)
        return np.clip(z, -self.clip_obs, self.clip_obs).astype(np.float32)


def _from_fields(fields: dict[str, Any]) -> FrozenNormalization:
    if not isinstance(fields, dict) or set(fields) != {"mean", "var", "epsilon", "clip_obs"}:
        raise ValueError("Frozen normalization JSON requires mean, var, epsilon and clip_obs.")
    mean = np.asarray(fields["mean"], dtype=np.float64)
    var = np.asarray(fields["var"], dtype=np.float64)
    epsilon, clip_obs = float(fields["epsilon"]), float(fields["clip_obs"])
    if mean.ndim != 1 or not mean.size or mean.shape != var.shape:
        raise ValueError("Provide equally sized, nonempty vector mean and var.")
    if not np.isfinite(mean).all() or not np.isfinite(var).all() or (var < 0).any():
        raise ValueError("Frozen mean and variance must be finite and variance nonnegative.")
    if not all(math.isfinite(v) and v > 0.0 for v in (epsilon, clip_obs)):
        raise ValueError("Frozen epsilon and clip_obs must be finite and positive.")
    mean.setflags(write=False)
    var.setflags(write=False)
    return FrozenNormalization(mean, var, epsilon, clip_obs)


def load_frozen_normalization(path: str | Path) -> FrozenNormalization:
    """Read vector statistics exported by save_frozen_normalization."""
    return _from_fields(json.loads(Path(path).read_text(encoding="utf-8")))


def save_frozen_normalization(vec_normalize: Any, path: str | Path) -> Path:
    """Copy vector statistics from an already loaded SB3 VecNormalize instance to JSON."""
    if not getattr(vec_normalize, "norm_obs", False):
        raise ValueError("The source VecNormalize must have observation normalization enabled.")
    rms = getattr(vec_normalize, "obs_rms", None)
    if rms is None or isinstance(rms, dict):
        raise ValueError("Only flat vector observation statistics are supported.")
    fields = {
        "mean": np.asarray(rms.mean).tolist(),
        "var": np.asarray(rms.var).tolist(),
        "epsilon": float(vec_normalize.epsilon),
        "clip_obs": float(vec_normalize.clip_obs),
    }
    _from_fields(fields)
    dest = Path(path)
    dest.write_text(json.dumps(fields, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return dest
