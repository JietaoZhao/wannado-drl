"""Legal actions remain selectable over the complete finite range of policy scores."""

import numpy as np
import pytest
import torch
from torch import nn

from wannado.drl.core.checkpoint import MARLPolicyBundle, PolicyBundle
from wannado.drl.core.networks import DiscreteActorCritic, MultiDiscreteActorCritic
from wannado.drl.core.obs_spec import vector_obs_spec
from wannado.drl.deploy.exporter import export_policy_deployment


@pytest.mark.parametrize("algo,key", [("qmix", "q_net"), ("vdn", "q_net"), ("mappo", "actor")])
def test_marl_bundle_never_chooses_a_disallowed_action(algo, key):
    model = nn.Linear(3, 2)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.copy_(torch.tensor([-1e20, -2e20]))
    bundle = MARLPolicyBundle(
        algo_id=algo,
        agents=["a", "b"],
        obs_dim=1,
        action_dim=2,
        is_discrete=True,
        hidden_dims=(4,),
        models={key: model},
    )
    obs = {"a": np.zeros(1), "b": np.zeros(1)}
    assert bundle.predict(obs, {"action_masks": {"a": [False, True], "b": [False, False]}}) == {"a": 1, "b": 0}


@pytest.mark.parametrize("multidiscrete", [False, True])
def test_actor_rejects_extreme_illegal_scores_and_preserves_empty_head(multidiscrete, tmp_path):
    spec = vector_obs_spec(1)
    if multidiscrete:
        model = MultiDiscreteActorCritic(spec, [2, 2])
        mask = [False, True, False, False]
        expected = [1, 0]
        meta = {"is_discrete": False, "action_nvec": [2, 2], "action_dim": 4}
    else:
        model = DiscreteActorCritic(spec, 2)
        mask = [False, True]
        expected = 1
        meta = {"is_discrete": True, "action_dim": 2}
    with torch.no_grad():
        model.actor[-1].weight.zero_()
        model.actor[-1].bias.fill_(-2e20)
    bundle = PolicyBundle(algo_id="ppo", policy_kind="actor_critic", model=model, obs_spec=spec, action_meta=meta)
    obs = np.zeros(1, dtype=np.float32)
    np.testing.assert_equal(bundle.predict(obs, {"action_mask": mask}), expected)
    report = export_policy_deployment(
        bundle, tmp_path, formats=["torchscript"], include_action_mask=True, num_parity_samples=1
    )
    exported = torch.jit.load(report.torchscript_path)
    np.testing.assert_equal(exported(torch.tensor(obs[None]), torch.tensor([mask]))[0].numpy(), expected)
    dist = model.get_dist(torch.tensor(obs[None]), torch.tensor([mask]))
    if multidiscrete:
        torch.testing.assert_close(dist.dists[1].probs, torch.tensor([[0.5, 0.5]]))
        dist = dist.dists[0]
    torch.testing.assert_close(dist.probs, torch.tensor([[0.0, 1.0]]))
