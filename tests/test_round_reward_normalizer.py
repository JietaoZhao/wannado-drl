"""Check reward-normalization moments against physically valid discounted samples."""

import numpy as np
import pytest

from wannado.drl.core.wrappers import RewardNormalizer, RunningMeanStd


def test_discounted_return_moments_restart_after_last_reward():
    normalizer = RewardNormalizer(gamma=0.5)
    reference = RunningMeanStd(())
    for reward, done, expected in [(2.0, False, 2.0), (4.0, True, 5.0), (1.0, False, 1.0)]:
        normalizer.normalize_batch(np.array([reward]), np.array([done]))
        reference.update(np.array([expected]))
        assert normalizer.ret_rms.mean == pytest.approx(reference.mean)
        assert normalizer.ret_rms.var == pytest.approx(reference.var)


def test_next_step_ignores_only_reset_slots_in_reward_statistics():
    normalizer = RewardNormalizer(num_envs=2, gamma=0.5)
    reference = RunningMeanStd(())
    normalizer.normalize_batch(np.array([2, 4]), np.array([True, False]))
    reference.update(np.array([2, 4]))
    result = normalizer.normalize_batch(np.array([0, 3]), np.array([True, False]), valid_mask=np.array([False, True]))
    reference.update(np.array([5]))
    assert normalizer.ret_rms.count == pytest.approx(reference.count)
    assert normalizer.ret_rms.mean == pytest.approx(reference.mean)
    assert normalizer.ret_rms.var == pytest.approx(reference.var)
    assert result[0] == 0
    count = normalizer.ret_rms.count
    normalizer.normalize_batch(np.zeros(2), np.ones(2, dtype=bool), valid_mask=np.zeros(2, dtype=bool))
    assert normalizer.ret_rms.count == count
