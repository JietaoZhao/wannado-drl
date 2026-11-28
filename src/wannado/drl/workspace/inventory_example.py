"""Fixed inventory controller and Gymnasium simulator for the acceptance quickstart."""

from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import nn

task_name = "Inventory replenishment · 28-day simulation"
simulation_only = True
reward_unit = "simulated margin units per 28-day episode"


class Inventory(gym.Env):
    """Order before walk-in demand is known. Booked units are known when ordering."""

    def __init__(self) -> None:
        super().__init__()
        self.action_space = gym.spaces.Discrete(6)  # Lots of four units.
        self.observation_space = gym.spaces.Box(
            low=np.array([0, 0], np.float32), high=np.array([32, 18], np.float32)
        )
        self.day = 0
        self.stock = 0
        self.booked = 0

    def _observe(self) -> np.ndarray:
        self.booked = int(self.np_random.choice([2, 3, 14, 18]))
        return np.array([self.stock, self.booked], dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.day = 0
        self.stock = 4
        return self._observe(), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if not self.action_space.contains(action):
            raise ValueError("Order must be an integer between zero and five lots.")
        ordered = min(4 * int(action), 32 - self.stock)
        demand = self.booked + int(self.np_random.poisson(2))
        sold = min(self.stock + ordered, demand)
        self.stock += ordered - sold
        self.day += 1
        terms = {"sales": 4.0 * sold, "purchase": -1.0 * ordered,
                 "holding": -0.8 * self.stock, "shortage": -3.0 * (demand - sold)}
        info = {"reward_terms": terms, "task_metrics": {"fill_rate": sold / demand}, "cost": float(demand - sold)}
        return self._observe(), sum(terms.values()), self.day == 28, False, info


class BookingPolicy(nn.Module):
    """White-box reference controller expressed as discrete-action logits."""

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        stock, booked = obs.unbind(dim=-1)
        target = (booked + 3.0 - stock).clamp(min=0)
        orders = torch.arange(6, device=obs.device, dtype=obs.dtype) * 4
        return -(target.unsqueeze(-1) - orders).abs()


def make_env() -> Inventory:
    return Inventory()


def make_policy() -> BookingPolicy:
    return BookingPolicy()


def heuristic_fn(obs: np.ndarray, info: dict[str, Any]) -> int:
    """Standing reorder-to-12 rule that ignores bookings."""
    return int(np.clip(round((12.0 - obs[0]) / 4), 0, 5))
