"""Metrics, bootstrap confidence intervals and subgroup analysis for anomaly scores."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data import ABNORMAL_CLASSES, ROOT

RESULTS_PATH = ROOT / "reports" / "results.csv"
RESULT_KEYS = ["model", "split", "comparison", "metric"]
METRICS: dict[str, Callable] = {"AUROC": roc_auc_score, "AUPRC": average_precision_score}
SEED = 42


def bootstrap_ci(
    metric: Callable,
    labels: np.ndarray,
    scores: np.ndarray,
    patients: np.ndarray,
    n_resamples: int = 1000,
    seed: int = SEED,
) -> tuple[float, float]:
    """Percentile 95% CI. Resamples patients, not records: one patient's ECGs are not independent.

    Drawing a patient k times is the same as giving their records weight k.
    """
    rng = np.random.default_rng(seed)
    codes, unique = pd.factorize(np.asarray(patients))
    n = len(unique)
    labels, scores = np.asarray(labels, dtype=bool), np.asarray(scores)
    values = []
    for _ in range(n_resamples):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)[codes]
        if weights[labels].any() and weights[~labels].any():
            values.append(metric(labels, scores, sample_weight=weights))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def comparisons(cohort: pd.DataFrame) -> dict[str, pd.Series]:
    """Masks of the abnormal side of each comparison. The other side is always strict normals."""
    masks = {"any abnormal": cohort["is_abnormal"]}
    masks |= {name: cohort["is_abnormal"] & cohort[name] for name in ABNORMAL_CLASSES}
    masks["NORM + another class"] = cohort["group"] == "mixed"
    return masks


def evaluate(
    scores: pd.Series, cohort: pd.DataFrame, model: str, split: str, n_resamples: int = 1000
) -> pd.DataFrame:
    """Return AUROC and AUPRC with CIs for each comparison against strict normals."""
    cohort = cohort.loc[scores.index]
    normal = cohort["is_strict_normal"]
    rows = []
    for name, mask in comparisons(cohort).items():
        keep = normal | mask
        labels, s, patients = mask[keep], scores[keep], cohort.loc[keep, "patient_id"]
        for metric_name, metric in METRICS.items():
            low, high = bootstrap_ci(metric, labels, s, patients, n_resamples)
            rows.append(
                {
                    "model": model,
                    "split": split,
                    "comparison": name,
                    "metric": metric_name,
                    "value": metric(labels, s),
                    "ci_low": low,
                    "ci_high": high,
                    "n_abnormal": int(labels.sum()),
                    "n_normal": int((~labels).sum()),
                }
            )
    return pd.DataFrame(rows)


def shuffled_auroc(
    labels: np.ndarray, scores: np.ndarray, repeats: int = 100, seed: int = SEED
) -> float:
    """Mean AUROC after shuffling the labels. Anything but 0.5 points to a bug."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    return float(np.mean([roc_auc_score(rng.permutation(labels), scores) for _ in range(repeats)]))


def subgroup_auroc(
    scores: pd.Series,
    labels: pd.Series,
    groups: pd.Series,
    patients: pd.Series,
    n_resamples: int = 1000,
) -> pd.DataFrame:
    """AUROC with CI within each subgroup, such as an age band or sex."""
    rows = {}
    for name, index in labels.groupby(groups, observed=True).groups.items():
        y, s = labels.loc[index].astype(bool), scores.loc[index]
        row = {"n_abnormal": int(y.sum()), "n_normal": int((~y).sum())}
        if row["n_abnormal"] and row["n_normal"]:
            row["AUROC"] = roc_auc_score(y, s)
            row["ci_low"], row["ci_high"] = bootstrap_ci(
                roc_auc_score, y, s, patients.loc[index], n_resamples
            )
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def save_results(results: pd.DataFrame, path: Path = RESULTS_PATH) -> None:
    """Add rows to the results file, replacing earlier rows for the same model and comparison."""
    if path.exists():
        results = pd.concat([pd.read_csv(path), results])
    results = results.drop_duplicates(RESULT_KEYS, keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False, float_format="%.4f")


def format_results(results: pd.DataFrame) -> pd.DataFrame:
    """Show results as "0.87 (0.85-0.89)", one row per comparison."""
    text = results.apply(
        lambda r: f"{r['value']:.2f} ({r['ci_low']:.2f}\N{EN DASH}{r['ci_high']:.2f})", axis=1
    )
    table = results.assign(text=text).pivot(
        index="comparison", columns=["model", "metric"], values="text"
    )
    return table.reindex(results["comparison"].unique())
