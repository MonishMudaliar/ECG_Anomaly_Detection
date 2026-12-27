"""Clinical features measured on the filtered ECG, for the interpretable baseline.

``python -m src.features`` caches the train and validation features. Test-fold features are only
built for Phase 4, with ``--test``.
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import neurokit2 as nk
import numpy as np
import pandas as pd

from src.data import FS, LEADS, get_split, load_signals
from src.preprocess import COHORT_PATH, PROCESSED_DIR, bandpass

LEAD_II = LEADS.index("II")
LEAD_V5 = LEADS.index("V5")
MS = 1000 / FS

RHYTHM = ("hr", "sdnn", "rmssd")
INTERVALS = ("qrs", "pr", "qt", "qtc")
AMPLITUDES = tuple(f"{lead}_{stat}" for lead in LEADS for stat in ("std", "range"))
MEASURES = RHYTHM + INTERVALS + AMPLITUDES
FLAGS = tuple(f"{name}_missing" for name in RHYTHM + INTERVALS)


def rhythm_features(r_peaks: np.ndarray) -> dict[str, float]:
    """Mean heart rate (bpm), SDNN and RMSSD (ms) from R-peak sample positions."""
    rr = np.diff(r_peaks) * MS
    return {
        "hr": 60_000 / rr.mean() if len(rr) >= 1 else np.nan,
        "sdnn": rr.std(ddof=1) if len(rr) >= 2 else np.nan,
        "rmssd": np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) >= 2 else np.nan,
    }


def find_r_peaks(lead: np.ndarray) -> np.ndarray:
    """R-peak positions in one lead; empty when neurokit2 finds none or fails."""
    try:
        return np.asarray(nk.ecg_peaks(lead, sampling_rate=FS)[1]["ECG_R_Peaks"], dtype=int)
    except (ValueError, IndexError, KeyError, TypeError, ZeroDivisionError):
        return np.array([], dtype=int)


def steadiest_rhythm(peaks_by_lead: list[np.ndarray]) -> dict[str, float]:
    """Rhythm features from the lead with the most regular beats (lowest SDNN).

    A truly irregular rhythm is irregular in every lead, while a missed or doubled beat usually
    affects only one. On training normals without a rhythm finding, this cut false irregularity
    (SDNN > 150 ms) from about 3% with lead II alone to 0.3%.
    """
    candidates = [rhythm_features(peaks) for peaks in peaks_by_lead]
    return min(candidates, key=lambda f: np.nan_to_num(f["sdnn"], nan=np.inf))


def interval_features(lead: np.ndarray, r_peaks: np.ndarray, hr: float) -> dict[str, float]:
    """Median QRS, PR and QT over beats, and QTc by Bazett's formula, in ms.

    neurokit2's "prominence" method is used because, on PTB-XL training records, it separated
    first-degree AV block (PR) and left bundle branch block (QRS) from normal better than the
    default "dwt" method. Its QRS durations run short in absolute terms.
    """
    waves = nk.ecg_delineate(lead, r_peaks, sampling_rate=FS, method="prominence")[1]
    at = {name: np.asarray(waves[name], dtype=float) for name in waves}

    def median_ms(start: str, end: str) -> float:
        lengths = at[end] - at[start]
        lengths = lengths[lengths > 0]
        return float(np.median(lengths) * MS) if len(lengths) else np.nan

    qt = median_ms("ECG_R_Onsets", "ECG_T_Offsets")
    return {
        "qrs": median_ms("ECG_R_Onsets", "ECG_R_Offsets"),
        "pr": median_ms("ECG_P_Onsets", "ECG_R_Onsets"),
        "qt": qt,
        "qtc": qt / np.sqrt(60 / hr),
    }


def extract(filtered: np.ndarray) -> dict[str, float]:
    """Return every feature for one filtered (time, 12) recording in mV; NaN where it failed."""
    features = dict.fromkeys(MEASURES, np.nan)
    features |= {f"{lead}_std": float(v) for lead, v in zip(LEADS, filtered.std(0), strict=True)}
    features |= {
        f"{lead}_range": float(v) for lead, v in zip(LEADS, np.ptp(filtered, axis=0), strict=True)
    }
    lead = filtered[:, LEAD_II].astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_peaks = find_r_peaks(lead)
        features |= steadiest_rhythm([r_peaks, find_r_peaks(filtered[:, LEAD_V5].astype(float))])
        # neurokit2 raises assorted errors when it finds too few beats or waves.
        try:
            features |= interval_features(lead, r_peaks, features["hr"])
        except (ValueError, IndexError, KeyError, TypeError, ZeroDivisionError):
            pass
    features |= {f"{name}_missing": float(np.isnan(features[name])) for name in RHYTHM + INTERVALS}
    return features


def _extract_many(raw: np.ndarray) -> list[dict[str, float]]:
    return [extract(record) for record in bandpass(raw)]


def features_path(split: str) -> Path:
    return PROCESSED_DIR / f"features_{split}.parquet"


def build(split: str, *, final: bool = False, workers: int = 6, chunk: int = 200) -> pd.DataFrame:
    """Extract and cache the features of every analysed record in a split."""
    cohort = pd.read_parquet(COHORT_PATH)
    rows = get_split(cohort, split, final=final)
    ids = rows.index[rows["analysed"]]
    raw = load_signals(cohort)
    positions = np.array_split(cohort.index.get_indexer(ids), max(1, len(ids) // chunk))
    with ProcessPoolExecutor(workers) as pool:
        parts = pool.map(_extract_many, (np.asarray(raw[p]) for p in positions))
        records = [record for part in parts for record in part]
    features = pd.DataFrame(records, index=ids)[[*MEASURES, *FLAGS]]
    features.to_parquet(features_path(split))
    return features


def load_features(split: str) -> pd.DataFrame:
    return pd.read_parquet(features_path(split))


def reference_ranges(normals: pd.DataFrame, coverage: float = 0.95) -> pd.DataFrame:
    """Central range of each measure in the training strict normals, as clinical labs report it."""
    tail = (1 - coverage) / 2
    ranges = normals[list(MEASURES)].quantile([tail, 0.5, 1 - tail]).T
    return ranges.set_axis(["low", "median", "high"], axis=1)


def out_of_range(features: pd.Series, ranges: pd.DataFrame) -> pd.DataFrame:
    """List the measures of one record outside the reference range, furthest first.

    ``excess`` is the distance beyond the limit, in widths of the reference range.
    """
    table = ranges.assign(value=features[ranges.index].astype(float))
    beyond = np.maximum(table["value"] - table["high"], table["low"] - table["value"])
    table["excess"] = beyond / (table["high"] - table["low"])
    return table[table["excess"] > 0].sort_values("excess", ascending=False)


if __name__ == "__main__":
    # "--test" rebuilds the test-fold features on a new device, for notebook 04.
    for name in ("test",) if "--test" in sys.argv else ("train", "val"):
        table = build(name, final=name == "test")
        print(f"{name}: {len(table)} records; missing (%):")
        print((table[list(FLAGS)].mean() * 100).round(2).to_string())
