import numpy as np
import pandas as pd
import pytest

from src import features as ft
from src.models import anomaly_score, fit_isolation_forest


def synthetic_ecg(heart_rate=60, p_time=-0.16, qrs_width=0.012):
    """Gaussian P, Q, R, S and T waves at known times (s) around each R peak, on all 12 leads."""
    time = np.arange(1000) / 100
    waves = [
        (0.15, p_time, 0.02),
        (-0.1, -2.5 * qrs_width, qrs_width),
        (1.0, 0.0, qrs_width),
        (-0.2, 2.5 * qrs_width, qrs_width),
        (0.3, 0.28, 0.04),
    ]
    lead = np.zeros(1000)
    for beat in np.arange(0.5, 10, 60 / heart_rate):
        for height, offset, width in waves:
            lead += height * np.exp(-0.5 * ((time - beat - offset) / width) ** 2)
    return np.tile(lead[:, None], (1, 12)).astype(np.float32)


@pytest.mark.parametrize("heart_rate", [60, 90])
def test_heart_rate_and_qtc_on_synthetic_ecg(heart_rate):
    f = ft.extract(synthetic_ecg(heart_rate))
    assert f["hr"] == pytest.approx(heart_rate, abs=2)
    assert f["qtc"] == pytest.approx(f["qt"] * np.sqrt(f["hr"] / 60))
    assert not any(f[name] for name in ft.FLAGS)


def test_intervals_follow_the_waves():
    base = ft.extract(synthetic_ecg())
    late = ft.extract(synthetic_ecg(p_time=-0.22))
    wide = ft.extract(synthetic_ecg(qrs_width=0.024))
    assert late["pr"] - base["pr"] == pytest.approx(60, abs=10)
    assert wide["qrs"] > base["qrs"] + 20


def test_rhythm_features_by_hand():
    f = ft.rhythm_features(np.array([0, 100, 190, 300]))  # RR = 1000, 900, 1100 ms
    assert f["hr"] == pytest.approx(60)
    assert f["sdnn"] == pytest.approx(100)
    assert f["rmssd"] == pytest.approx(np.sqrt((100**2 + 200**2) / 2))


def test_rhythm_ignores_a_missed_beat_in_one_lead():
    regular = np.arange(50, 1000, 100)
    f = ft.steadiest_rhythm([np.delete(regular, 4), regular])
    assert f["sdnn"] == pytest.approx(0)
    assert ft.steadiest_rhythm([np.array([], dtype=int), regular])["hr"] == pytest.approx(60)
    irregular = np.array([50, 130, 260, 330, 480])
    assert ft.steadiest_rhythm([irregular, irregular + 1])["sdnn"] > 150


def test_failed_delineation_is_flagged_not_raised():
    f = ft.extract(np.zeros((1000, 12), dtype=np.float32))
    assert np.isnan(f["qrs"])
    assert f["qrs_missing"] == 1.0
    assert f["II_std"] == 0.0


def test_test_fold_features_are_guarded():
    if not ft.COHORT_PATH.exists():
        pytest.skip("run python -m src.preprocess first")
    with pytest.raises(PermissionError):
        ft.build("test")


def test_out_of_range():
    ranges = pd.DataFrame({"low": [60, 80], "median": [70, 90], "high": [100, 100]}, ["hr", "qrs"])
    table = ft.out_of_range(pd.Series({"hr": 75, "qrs": 140}), ranges)
    assert table.index.tolist() == ["qrs"]
    assert table["excess"].item() == pytest.approx(2)


def test_isolation_forest_scores_outliers_higher():
    rng = np.random.default_rng(0)
    normals = pd.DataFrame(rng.normal(size=(500, 4)), columns=list("abcd"))
    normals.iloc[0, 0] = np.nan
    model = fit_isolation_forest(normals)
    outliers = pd.DataFrame(rng.normal(8, 1, size=(50, 4)), columns=list("abcd"))
    assert anomaly_score(model, outliers).min() > np.median(anomaly_score(model, normals))
