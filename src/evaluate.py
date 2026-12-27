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


def flag_rate(
    flagged: pd.Series, patients: pd.Series, n_resamples: int = 1000, seed: int = SEED
) -> dict[str, float]:
    """Share of records flagged, with a patient-bootstrap 95% CI.

    This is the false-alarm rate when given normals, and the sensitivity when given abnormals.
    """
    values = np.asarray(flagged, dtype=float)
    codes, unique = pd.factorize(np.asarray(patients))
    totals = np.bincount(codes, weights=values)
    counts = np.bincount(codes)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(unique), size=(n_resamples, len(unique)))
    low, high = np.percentile(totals[draws].sum(1) / counts[draws].sum(1), [2.5, 97.5])
    return {"rate": values.mean(), "ci_low": low, "ci_high": high, "n": len(values)}


def same_age_auroc(
    labels: np.ndarray, score_and_age: np.ndarray, sample_weight: np.ndarray | None = None
) -> float:
    """AUROC that only compares an abnormal with normals of the same 5-year age band.

    Takes a two-column array (score, age), so it can be passed to ``bootstrap_ci``. Each band
    counts in proportion to its number of abnormal-normal pairs.
    """
    labels = np.asarray(labels, dtype=bool)
    scores, band = score_and_age[:, 0], score_and_age[:, 1] // 5
    weights = np.ones(len(labels)) if sample_weight is None else np.asarray(sample_weight)
    total = pairs = 0.0
    for b in np.unique(band):
        rows = (band == b) & (weights > 0)
        n_pairs = weights[rows & labels].sum() * weights[rows & ~labels].sum()
        if n_pairs:
            total += n_pairs * roc_auc_score(
                labels[rows], scores[rows], sample_weight=weights[rows]
            )
            pairs += n_pairs
    return total / pairs


def predictive_values(sensitivity: float, false_alarm_rate: float, prevalence: float) -> dict:
    """PPV and NPV when the given share of patients is abnormal."""
    true_pos, false_pos = sensitivity * prevalence, false_alarm_rate * (1 - prevalence)
    true_neg, false_neg = (1 - false_alarm_rate) * (1 - prevalence), (1 - sensitivity) * prevalence
    return {"PPV": true_pos / (true_pos + false_pos), "NPV": true_neg / (true_neg + false_neg)}


def beat_part_error(squared_error: np.ndarray, r_peaks: list[np.ndarray]) -> pd.DataFrame:
    """Mean error per record in the P, QRS and ST-T parts of the beat, from (N, time, lead) error.

    QRS is within 60 ms of the R peak, ST-T from 80 to 400 ms after it, and P from 240 to 80 ms
    before it. The first and last 0.5 s are left out, because filtering is unreliable there.
    """
    offsets = {"QRS": (-6, 7), "ST-T": (8, 41), "P": (-24, -7)}
    per_time = squared_error.mean(axis=2)
    n_time = per_time.shape[1]
    rows = []
    for error, peaks in zip(per_time, r_peaks, strict=True):
        taken = np.zeros(n_time, dtype=bool)
        taken[:50] = taken[-50:] = True
        row = {}
        for part, (start, end) in offsets.items():
            mask = np.zeros(n_time, dtype=bool)
            for r in peaks:
                mask[max(0, r + start) : max(0, r + end)] = True
            mask &= ~taken
            taken |= mask
            row[part] = error[mask].mean() if mask.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)[["P", "QRS", "ST-T"]]
