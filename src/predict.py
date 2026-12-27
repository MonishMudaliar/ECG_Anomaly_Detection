"""Score one ECG with the frozen models: the code behind the demo app.

``python -m src.predict`` rebuilds ``models/deployment.json`` (threshold, colour scale and normal
ranges, all from training and validation normals) and the example ECGs in ``app/samples/``.
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from torch import nn

from src.calibrate import conformal_threshold
from src.data import FS, LEADS, N_SAMPLES, ROOT, get_split, load_metadata, load_record
from src.features import extract, load_features, out_of_range, reference_ranges
from src.models import reconstruct
from src.preprocess import bandpass, load_processed, load_stats, normalize, quality_flags
from src.train import load_model, model_path

DEPLOYMENT_PATH = ROOT / "models" / "deployment.json"
SAMPLES_DIR = ROOT / "app" / "samples"
MAX_MV = 50.0

# The median-scoring test record of each kind, among records without noise notes.
SAMPLES = {
    694: "Normal, correctly not flagged",
    16046: "Left bundle branch block, flagged",
    18592: "Myocardial infarction with extra beats, flagged",
    5830: "Left ventricular hypertrophy, flagged",
    21017: "Abnormal T waves, missed by the model",
    2910: "Labelled normal but flagged (extra beats)",
}


@dataclass
class Prediction:
    score: float
    threshold: float
    signal: np.ndarray  # normalized (time, lead)
    reconstruction: np.ndarray
    out_of_range: pd.DataFrame

    @property
    def flagged(self) -> bool:
        return self.score > self.threshold


@dataclass
class Detector:
    model: nn.Module
    stats: dict[str, np.ndarray]
    threshold: float
    error_scale: float
    ranges: pd.DataFrame

    @classmethod
    def load(cls) -> "Detector":
        saved = json.loads(DEPLOYMENT_PATH.read_text(encoding="utf-8"))
        ranges = pd.DataFrame(saved["ranges"]).T
        return cls(
            load_model(model_path("final", 0)),
            load_stats(),
            saved["threshold"],
            saved["error_scale"],
            ranges,
        )

    def predict(self, raw_mv: np.ndarray) -> Prediction:
        """Score one raw (1000, 12) recording in mV, exactly as in the evaluation."""
        filtered = bandpass(raw_mv[None])
        signal = normalize(filtered, self.stats)
        rebuilt = reconstruct(self.model, signal)
        features = pd.Series(extract(filtered[0]))
        return Prediction(
            score=float(((signal - rebuilt) ** 2).mean()),
            threshold=self.threshold,
            signal=signal[0],
            reconstruction=rebuilt[0],
            out_of_range=out_of_range(features, self.ranges),
        )


def read_ecg_csv(source) -> np.ndarray:
    """Read a 12-lead CSV (100 Hz, 10 s, mV, one named column per lead) as (1000, 12).

    Columns may come in any order and case; other columns are ignored. Raises ValueError with a
    message for the user when the file does not fit.
    """
    try:
        table = pd.read_csv(source)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise ValueError("The file could not be read as a CSV.") from error
    table.columns = [str(name).strip().upper() for name in table.columns]
    missing = [lead for lead in LEADS if lead not in table.columns]
    if missing:
        raise ValueError(f"Missing lead columns: {', '.join(missing)}.")
    if table.columns.duplicated().any():
        raise ValueError("Two columns have the same name.")
    if len(table) != N_SAMPLES:
        raise ValueError(
            f"Expected {N_SAMPLES} rows (10 s at {FS} Hz), found {len(table)}. "
            "Resample or cut the recording first."
        )
    signal = table[list(LEADS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    if not np.isfinite(signal).all():
        raise ValueError("Some values are missing or not numbers.")
    if np.abs(signal).max() > MAX_MV:
        raise ValueError(f"Values above {MAX_MV:.0f} mV: the file is probably in µV, not mV.")
    check = quality_flags(signal[None]).iloc[0]
    if check["bad_quality"]:
        raise ValueError("At least one lead is flat or saturated, so it cannot be scored.")
    return signal


def export() -> None:
    cohort, signals = load_processed()
    val = get_split(cohort, "val")
    normals = val[val["is_strict_normal"] & val["analysed"]].sort_index()
    x = np.asarray(signals[cohort.index.get_indexer(normals.index)])
    error = (x - reconstruct(load_model(model_path("final", 0)), x)) ** 2

    train = load_features("train")
    ranges = reference_ranges(train[cohort.loc[train.index, "is_strict_normal"]])
    saved = {
        "threshold": conformal_threshold(error.mean(axis=(1, 2))),
        "error_scale": float(np.quantile(error, 0.995)),
        "ranges": ranges.T.to_dict(),
    }
    DEPLOYMENT_PATH.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    files = load_metadata()["filename_lr"]
    for ecg_id in SAMPLES:
        table = pd.DataFrame(load_record(files[ecg_id]), columns=LEADS)
        table.to_csv(SAMPLES_DIR / f"{ecg_id}.csv", index=False, float_format="%.3f")
    print(f"threshold {saved['threshold']:.4f}; {len(SAMPLES)} examples written")


if __name__ == "__main__":
    export()
