"""Verify continuous policy density and gradients under the affine tanh map."""

import math

import numpy as np
import pytest
import torch

from wannado.drl.core.networks import SquashedGaussianActor


@pytest.mark.parametrize("bias", [0.0, 15.0, -15.0])
def test_squashed_actor_affine_jacobian_and_gradient(bias):
    scale = np.array([0.000001, 3.0], dtype=np.float32)
    actor = SquashedGaussianActor(1, 2, -scale, scale, (4,))
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        actor.mean_head.bias.fill_(bias)
    obs = torch.zeros((1, 1))
    mean, log_std = actor(obs)
    action, log_density = actor.get_action(obs, deterministic=True)
    mu = mean.detach().double()
    normal_log_density = -0.5 * math.log(2.0 * math.pi) - log_std.detach().double()
    expected = (normal_log_density - torch.log(torch.as_tensor(scale).double()) + 2.0 * torch.log(torch.cosh(mu))).sum(
        dim=-1, keepdim=True
    )
    torch.testing.assert_close(action, torch.tensor(scale) * torch.tanh(mean))
    torch.testing.assert_close(log_density.double(), expected, rtol=1e-6, atol=1e-6)
    log_density.sum().backward()
    torch.testing.assert_close(actor.mean_head.bias.grad, (2.0 * torch.tanh(mu)).squeeze(0).float())
