"""Split conformal threshold (FR-9, OBJ-3). Config: configs/conformal.yaml.

What you write:
    - Calibration scores s_1..s_n = scores of fold-9 STRICT NORMALS.
    - alpha = 0.05; k = ceil((n + 1) * (1 - alpha)); tau = k-th smallest (tau = inf if k > n).
    - Flag a record if score > tau.
    - Coverage check on fold-10 strict normals: false-alarm rate <= alpha, allowing
      about +/- 2 * sqrt(alpha * (1 - alpha) / n_test).
    - Sensitivity at tau per superclass.

Tests: tests/test_conformal.py
"""
