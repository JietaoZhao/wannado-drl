"""Compare continuous MAPPO rollout and checkpoint distributions, and test monotonic mixing."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from wannado.drl import MAPPOConfig, train_mappo
from wannado.drl.core.checkpoint import MARLPolicyBundle
from wannado.drl.core.networks import QMixMixer


class ContinuousTeam:
    possible_agents = ("a", "b")

    def action_space(self, agent):
        return gym.spaces.Box(np.array([-3.0], dtype=np.float32), np.array([1.0], dtype=np.float32))

    def observation_space(self, agent):
        return gym.spaces.Box(-1, 1, (1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        return {a: np.zeros(1, dtype=np.float32) for a in self.possible_agents}, {}

    def step(self, actions):
        obs, info = self.reset()
        return (
            obs,
            {a: float(actions[a][0]) for a in self.possible_agents},
            dict.fromkeys(self.possible_agents, True),
            dict.fromkeys(self.possible_agents, False),
            info,
        )


@pytest.mark.parametrize("share", [True, False])
def test_mappo_bundle_preserves_continuous_sampling_and_checkpoint(share, tmp_path):
    result = train_mappo(
        ContinuousTeam,
        MAPPOConfig(
            share_parameters=share,
            total_timesteps=8,
            n_steps=4,
            update_epochs=1,
            minibatch_size=2,
            seed=2,
            eval_episodes=1,
        ),
    )
    bundle = result.policy_bundle
    obs, _ = ContinuousTeam().reset()
    means = bundle.predict(obs, deterministic=True)
    torch.manual_seed(79)
    samples = bundle.predict(obs, deterministic=False)
    assert any(not np.array_equal(means[a], samples[a]) for a in bundle.agents)
    payload = torch.load(bundle.save(tmp_path / "team.pt"), weights_only=True)
    assert len(payload["actor_logstd"]) == 1
    restored = MARLPolicyBundle.from_payload(payload)
    torch.manual_seed(79)
    for a, value in restored.predict(obs, deterministic=False).items():
        np.testing.assert_array_equal(value, samples[a])
    # Legacy checkpoints contain deterministic policy parameters only.
    del payload["actor_logstd"]
    legacy = MARLPolicyBundle.from_payload(payload)
    for a, value in legacy.predict(obs).items():
        np.testing.assert_array_equal(value, means[a])
    with pytest.raises(ValueError, match="actor_logstd"):
        legacy.predict(obs, deterministic=False)


def test_qmix_total_q_is_monotone_in_each_agent_value():
    with torch.random.fork_rng():
        torch.manual_seed(19)
        mixer = QMixMixer(3, 4, 8)
        values = torch.randn(6, 3, requires_grad=True)
        states = torch.randn(6, 4)
        total = mixer(values, states)
        (grad,) = torch.autograd.grad(total.sum(), values)
        assert (grad >= 0).all()
        for agent in range(3):
            bumped = values.detach().clone()
            bumped[:, agent] += 0.15
            assert (mixer(bumped, states) >= total.detach() - 1e-6).all()
