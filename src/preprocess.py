"""Signal quality checks, band-pass filtering and per-lead normalization.

``python -m src.preprocess`` builds everything later phases need from the raw records.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from src.data import FS, LEADS, ROOT, get_split, load_metadata, load_signals

PROCESSED_DIR = ROOT / "data" / "processed"
STATS_PATH = ROOT / "models" / "norm_stats.json"
SIGNALS_PATH = PROCESSED_DIR / "signals.npy"
COHORT_PATH = PROCESSED_DIR / "cohort.parquet"

BAND_HZ = (0.5, 40.0)
FILTER_ORDER = 4

FLAT_SECONDS = 2.0
RAIL_SECONDS = 0.1
RAIL_MIN_MV = 5.0

CHUNK = 1000


def bandpass(signals: np.ndarray) -> np.ndarray:
    """Zero-phase 0.5-40 Hz Butterworth band-pass along the time axis of (..., time, lead)."""
    sos = butter(FILTER_ORDER, BAND_HZ, btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, signals, axis=-2).astype(np.float32)


def longest_run(mask: np.ndarray) -> np.ndarray:
    """Return the longest run of True along the time axis of (record, time, lead)."""
    longest = np.zeros((mask.shape[0], mask.shape[2]), dtype=int)
    current = np.zeros_like(longest)
    for t in range(mask.shape[1]):
        current = (current + 1) * mask[:, t]
        np.maximum(longest, current, out=longest)
    return longest


def quality_flags(signals: np.ndarray) -> pd.DataFrame:
    """Count unusable leads per record in the raw (N, time, lead) signals, in mV.

    - flat: the value does not change at all for 2 s or more (a disconnected electrode)
    - saturated: the value sticks at the lead's own extreme, beyond 5 mV, for 0.1 s or more
    """
    flat, saturated = [], []
    for start in range(0, len(signals), CHUNK):
        x = np.asarray(signals[start : start + CHUNK])
        steady = np.diff(x, axis=1) == 0
        flat.append((longest_run(steady) >= FLAT_SECONDS * FS).sum(axis=1))
        size = np.abs(x)
        peak = size.max(axis=1, keepdims=True)
        at_rail = (size[:, 1:] == peak) & steady & (peak >= RAIL_MIN_MV)
        saturated.append((longest_run(at_rail) >= RAIL_SECONDS * FS).sum(axis=1))
    flags = pd.DataFrame(
        {"n_flat_leads": np.concatenate(flat), "n_saturated_leads": np.concatenate(saturated)}
    )
    flags["bad_quality"] = (flags["n_flat_leads"] > 0) | (flags["n_saturated_leads"] > 0)
    return flags


def fit_stats(filtered: np.ndarray) -> dict[str, np.ndarray]:
    """Per-lead mean and std over all records and samples of filtered (N, time, lead) signals."""
    return {
        "mean": filtered.mean(axis=(0, 1), dtype=np.float64),
        "std": filtered.std(axis=(0, 1), dtype=np.float64),
    }


def normalize(filtered: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    return ((filtered - stats["mean"]) / stats["std"]).astype(np.float32)


def save_stats(stats: dict[str, np.ndarray], path: Path = STATS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"leads": LEADS, "band_hz": BAND_HZ, "fs": FS}
    content |= {name: values.tolist() for name, values in stats.items()}
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def load_stats(path: Path = STATS_PATH) -> dict[str, np.ndarray]:
    content = json.loads(path.read_text(encoding="utf-8"))
    return {name: np.array(content[name]) for name in ("mean", "std")}


def preprocess(signals: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    """Filter and normalize raw signals. Every model input goes through this function."""
    return normalize(bandpass(signals), stats)


def add_cohort_status(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``analysed``: the record has a diagnostic class and no unusable lead."""
    return df.assign(analysed=~df["no_superclass"] & ~df["bad_quality"])


def build() -> None:
    df = load_metadata()
    raw = load_signals(df)
    df = add_cohort_status(df.join(quality_flags(raw).set_index(df.index)))

    train = get_split(df, "train")
    fit_ids = train.index[train["is_strict_normal"] & train["analysed"]]
    rows = np.sort(df.index.get_indexer(fit_ids))

    filtered = np.empty(raw.shape, dtype=np.float32)
    for start in range(0, len(raw), CHUNK):
        filtered[start : start + CHUNK] = bandpass(raw[start : start + CHUNK])
    stats = fit_stats(filtered[rows])
    save_stats(stats)
    for start in range(0, len(raw), CHUNK):
        filtered[start : start + CHUNK] = normalize(filtered[start : start + CHUNK], stats)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(SIGNALS_PATH, filtered)
    df.drop(columns="scp_codes").to_parquet(COHORT_PATH)
    print(f"{len(df)} records; {df['bad_quality'].sum()} with unusable leads")
    print(f"normalization fitted on {len(rows)} train strict normals")


def load_processed() -> tuple[pd.DataFrame, np.ndarray]:
    """Return the cohort table and the matching (N, 1000, 12) model inputs."""
    return pd.read_parquet(COHORT_PATH), np.load(SIGNALS_PATH, mmap_mode="r")


if __name__ == "__main__":
    build()
