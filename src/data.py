"""Load PTB-XL signals, labels and splits."""

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"

FS = 100
N_SAMPLES = 1000
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
ABNORMAL_CLASSES = CLASSES[1:]

TRAIN_FOLDS = tuple(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10

SPLIT_FOLDS = {"train": TRAIN_FOLDS, "val": (VAL_FOLD,), "test": (TEST_FOLD,)}

# PTB-XL masks ages above 89 as 300 to protect privacy.
AGE_MASK = 300
AGE_MASK_VALUE = 90


def load_metadata(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Return one row per record, with labels and split added.

    ``age`` is 90 where PTB-XL masks it (``age_masked``); so describe it with medians.
    """
    df = pd.read_csv(raw_dir / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(raw_dir / "scp_statements.csv", index_col=0)
    df["age_masked"] = df["age"] == AGE_MASK
    df["age"] = df["age"].mask(df["age_masked"], AGE_MASK_VALUE)
    df["sex"] = df["sex"].map({0: "male", 1: "female"})
    return add_split(add_labels(df, statements))


def add_labels(df: pd.DataFrame, statements: pd.DataFrame) -> pd.DataFrame:
    """Add diagnostic superclasses derived from ``scp_codes``.

    Only diagnostic statements count. A code counts whatever its likelihood: PTB-XL uses 0 for
    "likelihood not stated", so dropping those codes could let an abnormal record pass as normal.

    ``group`` is one of:

    - ``normal``: NORM is the only class (the strict normals)
    - ``abnormal``: one or more abnormal classes, without NORM
    - ``mixed``: NORM together with an abnormal class
    - ``no_class``: no diagnostic statement
    """
    to_class = statements.loc[statements["diagnostic"] == 1, "diagnostic_class"].to_dict()
    codes = df["scp_codes"].map(ast.literal_eval)
    classes = codes.map(lambda c: {to_class[code] for code in c if code in to_class})

    df = df.assign(scp_codes=codes)
    for name in CLASSES:
        df[name] = classes.map(lambda c, name=name: name in c).astype(bool)
    has_abnormal = df[list(ABNORMAL_CLASSES)].any(axis=1)
    df["is_strict_normal"] = df["NORM"] & ~has_abnormal
    df["is_abnormal"] = has_abnormal & ~df["NORM"]
    df["no_superclass"] = ~df["NORM"] & ~has_abnormal
    df["group"] = np.select(
        [df["is_strict_normal"], df["is_abnormal"], df["no_superclass"]],
        ["normal", "abnormal", "no_class"],
        default="mixed",
    )
    return df


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    fold_to_split = {fold: name for name, folds in SPLIT_FOLDS.items() for fold in folds}
    return df.assign(split=df["strat_fold"].map(fold_to_split))


def get_split(df: pd.DataFrame, split: str, *, final: bool = False) -> pd.DataFrame:
    """Return the rows of one split. The test fold needs ``final=True`` (Phase 4 only)."""
    if split not in SPLIT_FOLDS:
        raise ValueError(f"unknown split {split!r}; expected one of {list(SPLIT_FOLDS)}")
    if split == "test" and not final:
        raise PermissionError("Fold 10 is used once, in the final evaluation. Pass final=True.")
    return df[df["strat_fold"].isin(SPLIT_FOLDS[split])]


def load_record(filename: str, raw_dir: Path = RAW_DIR) -> np.ndarray:
    """Return one record in mV as a float32 array of shape (1000, 12), leads in LEADS order."""
    signal, meta = wfdb.rdsamp(str(raw_dir / filename))
    names = tuple(name.upper() for name in meta["sig_name"])
    if signal.shape != (N_SAMPLES, len(LEADS)) or names != LEADS or meta["fs"] != FS:
        raise ValueError(f"{filename}: unexpected format {signal.shape}, {names}, {meta['fs']} Hz")
    return signal.astype(np.float32)


def load_signals(
    df: pd.DataFrame, raw_dir: Path = RAW_DIR, cache_dir: Path = INTERIM_DIR
) -> np.ndarray:
    """Return all signals, shape (N, 1000, 12), in the row order of ``df``.

    The first call reads every record and caches the result; later calls memory-map the cache.
    """
    signals_path = cache_dir / "signals_100hz.npy"
    ids_path = cache_dir / "signals_100hz_ids.npy"
    ids = df.index.to_numpy()
    if signals_path.exists() and ids_path.exists() and np.array_equal(np.load(ids_path), ids):
        return np.load(signals_path, mmap_mode="r")

    signals = np.empty((len(df), N_SAMPLES, len(LEADS)), dtype=np.float32)
    with ThreadPoolExecutor() as pool:
        records = pool.map(lambda name: load_record(name, raw_dir), df["filename_lr"])
        for i, record in enumerate(records):
            signals[i] = record
    cache_dir.mkdir(parents=True, exist_ok=True)
    ids_path.unlink(missing_ok=True)  # an interrupted save must not look like a valid cache
    np.save(signals_path, signals)
    np.save(ids_path, ids)
    return signals
