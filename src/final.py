"""Score the test fold, once (Phase 4). Run with ``python -m src.final``.

Writes ``reports/final_scores.csv`` with the scores of the validation and test folds from the
frozen models. It refuses to run again: results on the test fold are final.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import ROOT, get_split
from src.features import build, features_path, load_features
from src.models import anomaly_score, autoencoder_scores, pick_device, squared_error
from src.preprocess import load_processed
from src.train import load_model, model_path

SCORES_PATH = ROOT / "reports" / "final_scores.csv"


def analysed(split: str, *, final: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Cohort rows and model inputs of the analysed records in one split, in the same order."""
    cohort, signals = load_processed()
    rows = get_split(cohort, split, final=final)
    rows = rows[rows["analysed"]].sort_index()
    return rows, np.asarray(signals[cohort.index.get_indexer(rows.index)])


def score_split(split: str, *, final: bool = False) -> pd.DataFrame:
    """Scores of every model for the analysed records in one split."""
    rows, x = analysed(split, final=final)
    if not features_path(split).exists():
        build(split, final=final)
    error = squared_error(load_model(model_path("final", 0), pick_device()), x)
    scores = autoencoder_scores(error, x).set_index(rows.index)
    scores.columns = ["autoencoder", "autoencoder_relative"]
    forest = joblib.load(ROOT / "models" / "isolation_forest.joblib")
    scores["isolation_forest"] = anomaly_score(forest, load_features(split).loc[rows.index])
    scores.insert(0, "split", split)
    return scores


def main(path: Path = SCORES_PATH) -> int:
    if path.exists():
        print(f"{path} exists: the test fold has already been scored. Not running again.")
        return 1
    scores = pd.concat([score_split("val"), score_split("test", final=True)])
    scores.to_csv(path, float_format="%.6g")
    print(scores["split"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
