"""Alert threshold by split conformal calibration."""

import math

import numpy as np


def conformal_threshold(normal_scores: np.ndarray, alpha: float = 0.05) -> float:
    """Threshold such that a new normal scores above it with probability of at most ``alpha``.

    This holds on average, provided new normals are exchangeable with the calibration normals.
    Returns infinity when there are too few calibration scores to give the guarantee.
    """
    scores = np.sort(np.asarray(normal_scores, dtype=float))
    if np.isnan(scores).any():
        raise ValueError("calibration scores contain NaN")
    # The small tolerance keeps floating-point error from pushing an exact integer up by one.
    k = math.ceil((len(scores) + 1) * (1 - alpha) - 1e-9)
    return float(scores[k - 1]) if k <= len(scores) else math.inf
