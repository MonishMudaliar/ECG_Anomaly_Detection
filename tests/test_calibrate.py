import math

import numpy as np
import pytest

from src.calibrate import conformal_threshold


def test_threshold_is_the_kth_smallest_score():
    # n = 19, alpha = 0.05: k = ceil(20 * 0.95) = 19, the largest score.
    assert conformal_threshold(np.arange(1, 20)) == 19
    # n = 99, alpha = 0.1: k = 90.
    assert conformal_threshold(np.random.default_rng(0).permutation(99) + 1, 0.1) == 90


def test_too_few_scores_never_alert():
    assert conformal_threshold(np.arange(18)) == math.inf


def test_nan_is_rejected():
    with pytest.raises(ValueError):
        conformal_threshold(np.array([1.0, np.nan]))


@pytest.mark.parametrize("alpha", [0.05, 0.2])
def test_false_alarm_rate_matches_alpha(alpha):
    rng = np.random.default_rng(0)
    rates = [
        (rng.uniform(size=1000) > conformal_threshold(rng.uniform(size=200), alpha)).mean()
        for _ in range(1000)
    ]
    assert np.mean(rates) <= alpha + 0.002
    assert np.mean(rates) == pytest.approx(alpha, abs=0.006)
