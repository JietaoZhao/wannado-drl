"""Validate unprojected policy commands against Gym action spaces and current masks."""

from __future__ import annotations

from typing import Any

import numpy as np

from wannado.drl.core.wrappers import UniversalGymAdapter


class PolicyActionError(ValueError):
    """The selected action would violate the simulator's declared input contract."""


def check_raw_action(env: UniversalGymAdapter, action: Any, info: dict[str, Any]) -> None:
    value = np.asarray(action)
    if value.dtype.kind not in "ifub" or not np.all(np.isfinite(value)):
        raise PolicyActionError("Policy command contains nonfinite or nonnumeric values.")
    if env.is_discrete or env.action_nvec is not None:
        nvec = env.action_nvec
        is_joint_index = env.is_discrete and (nvec is None or value.ndim == 0)
        sizes = [env.action_dim] if is_joint_index else list(nvec or ())
        if value.shape == ():
            value = value.reshape(1)
        if value.shape != (len(sizes),) or not np.array_equal(value, np.floor(value)):
            raise PolicyActionError(f"Expected {len(sizes)} integral discrete action indices; received {value}.")
        if (value < 0).any() or (value >= sizes).any():
            raise PolicyActionError(f"Discrete action {value} outside component sizes {sizes}.")
        if "action_mask" in info:
            mask = np.asarray(info["action_mask"]).reshape(-1)
            if not np.isin(mask, [False, True]).all():
                raise PolicyActionError("Action mask contains invalid entries.")
            if env.is_discrete and mask.size == env.action_dim:
                joint = int(value[0]) if is_joint_index else env.encode_action(value)
                if not mask[joint]:
                    raise PolicyActionError(f"Policy selected a masked action {value}.")
            else:
                if mask.size != sum(sizes):
                    raise PolicyActionError("Action mask does not match the discrete action components.")
                offset = 0
                for selected, count in zip(value, sizes, strict=True):
                    if not mask[offset + int(selected)]:
                        raise PolicyActionError(f"Policy selected a masked action {value}.")
                    offset += count
    else:
        if value.shape not in {tuple(env.action_space.shape or ()), (env.action_dim,)}:
            raise PolicyActionError(f"Policy command shape {value.shape} does not match the Box action space.")
        flat = value.reshape(-1)
        if (env.action_low is not None and (flat < env.action_low).any()) or (
            env.action_high is not None and (flat > env.action_high).any()
        ):
            raise PolicyActionError(f"Policy command {value} exceeds the declared Box bounds before clipping.")
