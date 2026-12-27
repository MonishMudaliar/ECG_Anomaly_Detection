"""Cohort counts and the baseline characteristics table ("Table 1")."""

import pandas as pd

from src.data import ABNORMAL_CLASSES, SPLIT_FOLDS

QUALITY_NOTES = {
    "baseline_drift": "Baseline drift noted",
    "static_noise": "Static noise noted",
    "burst_noise": "Burst noise noted",
    "electrodes_problems": "Electrode problem noted",
}


def cohort_counts(df: pd.DataFrame) -> dict[str, int]:
    """Count records at each step. Exclusions apply in order, so they add up exactly."""
    has_class = ~df["no_superclass"]
    return {
        "all": len(df),
        "excluded_no_class": int((~has_class).sum()),
        "excluded_quality": int((has_class & df["bad_quality"]).sum()),
        "analysed": int(df["analysed"].sum()),
    }


def group_by_split(df: pd.DataFrame) -> pd.DataFrame:
    """Analysed records per group (and per abnormal class) and split."""
    analysed = df[df["analysed"]]
    rows = {group: analysed["group"] == group for group in ("normal", "abnormal", "mixed")}
    rows |= {name: analysed["is_abnormal"] & analysed[name] for name in ABNORMAL_CLASSES}
    table = pd.DataFrame(
        {name: analysed.loc[mask, "split"].value_counts() for name, mask in rows.items()}
    ).T
    table = table.reindex(columns=list(SPLIT_FOLDS)).fillna(0).astype(int)
    return table.assign(total=table.sum(axis=1))


def _describe(group: pd.DataFrame) -> dict[str, str]:
    def share(mask: pd.Series) -> str:
        return f"{mask.sum():,} ({mask.mean():.1%})"

    q1, median, q3 = group["age"].quantile([0.25, 0.5, 0.75])
    rows = {
        "Records, n": f"{len(group):,}",
        "Patients, n": f"{group['patient_id'].nunique():,}",
        "Age, median (IQR)": f"{median:.0f} ({q1:.0f}\N{EN DASH}{q3:.0f})",
        "Female": share(group["sex"] == "female"),
    }
    rows |= {name: share(group[name]) for name in ABNORMAL_CLASSES}
    rows |= {label: share(group[column].notna()) for column, label in QUALITY_NOTES.items()}
    return rows


def table_one(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline characteristics of analysed records, normal vs. abnormal, overall and by split."""
    analysed = df[df["analysed"]]
    parts = {"overall": analysed} | {s: analysed[analysed["split"] == s] for s in SPLIT_FOLDS}
    columns = {
        (part, group): _describe(rows[rows["group"] == group])
        for part, rows in parts.items()
        for group in ("normal", "abnormal")
    }
    return pd.DataFrame(columns)
