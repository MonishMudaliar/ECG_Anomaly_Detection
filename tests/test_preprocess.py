import numpy as np
import pytest

from src import preprocess as pp

RNG = np.random.default_rng(0)
T = np.arange(1000) / 100


def sine(hz):
    return np.tile(np.sin(2 * np.pi * hz * T)[None, :, None], (1, 1, 12))


def noise(n=20):
    return RNG.normal(0.3, 0.5, size=(n, 1000, 12)).astype(np.float32)


@pytest.mark.parametrize(("hz", "low", "high"), [(0.1, 0, 0.05), (10, 0.95, 1.05), (49, 0, 0.1)])
def test_bandpass_gain(hz, low, high):
    middle = slice(200, 800)
    gain = pp.bandpass(sine(hz))[:, middle].std() / sine(hz)[:, middle].std()
    assert low <= gain <= high


def test_bandpass_does_not_shift_peaks():
    x = np.exp(-(((T - 5) / 0.03) ** 2))[None, :, None]
    assert pp.bandpass(x)[0, :, 0].argmax() == 500


def test_preprocess_standardizes_each_lead():
    x = noise() * np.arange(1, 13, dtype=np.float32)
    stats = pp.fit_stats(pp.bandpass(x))
    z = pp.preprocess(x, stats)
    assert z.shape == x.shape
    assert z.dtype == np.float32
    assert np.isfinite(z).all()
    np.testing.assert_allclose(z.mean(axis=(0, 1)), 0, atol=1e-3)
    np.testing.assert_allclose(z.std(axis=(0, 1)), 1, atol=1e-3)


def test_stats_round_trip(tmp_path):
    stats = pp.fit_stats(noise())
    pp.save_stats(stats, tmp_path / "stats.json")
    loaded = pp.load_stats(tmp_path / "stats.json")
    for name in stats:
        np.testing.assert_array_equal(loaded[name], stats[name])


def test_longest_run():
    mask = np.array([1, 1, 0, 1, 1, 1, 0, 1], dtype=bool)[None, :, None]
    assert pp.longest_run(mask).item() == 3


def test_quality_flags():
    x = noise(4)
    x[1, 100:400, 3] = 0.0  # 3 s disconnected
    x[2, 100:130, 5] = 10.0  # 0.3 s stuck at the rail
    x[3, 100:150, 7] = 0.0  # 0.5 s flat is not enough
    flags = pp.quality_flags(x)
    assert flags["n_flat_leads"].tolist() == [0, 1, 0, 0]
    assert flags["n_saturated_leads"].tolist() == [0, 0, 1, 0]
    assert flags["bad_quality"].tolist() == [False, True, True, False]


@pytest.mark.skipif(not pp.COHORT_PATH.exists(), reason="run python -m src.preprocess first")
def test_built_dataset():
    df, x = pp.load_processed()
    assert x.shape == (len(df), 1000, 12)
    rows = np.flatnonzero((df["split"] == "train") & df["is_strict_normal"] & df["analysed"])
    z = x[rows]
    assert np.isfinite(z).all()
    np.testing.assert_allclose(z.mean(axis=(0, 1), dtype=np.float64), 0, atol=1e-3)
    np.testing.assert_allclose(z.std(axis=(0, 1), dtype=np.float64), 1, atol=1e-3)
