import pandas as pd

from src.cohort import cohort_counts, group_by_split, table_one
from src.preprocess import add_cohort_status


def toy_cohort():
    groups = ["normal", "normal", "abnormal", "mixed", "no_class", "no_class", "normal"]
    df = pd.DataFrame(
        {
            "group": groups,
            "patient_id": [1, 1, 2, 3, 4, 5, 6],
            "age": [40, 60, 70, 50, 50, 50, 99],
            "sex": ["female", "male", "male", "male", "male", "male", "male"],
            "split": ["train", "val", "test", "train", "train", "train", "train"],
            "bad_quality": [False, False, False, False, False, True, True],
        }
    )
    df["no_superclass"] = df["group"] == "no_class"
    df["is_abnormal"] = df["group"] == "abnormal"
    df["MI"] = df["group"].isin(["abnormal", "mixed"])
    df[["STTC", "CD", "HYP"]] = False
    for name in ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems"):
        df[name] = None
    return add_cohort_status(df)


def test_exclusions_add_up_without_double_counting():
    counts = cohort_counts(toy_cohort())
    assert counts == {"all": 7, "excluded_no_class": 2, "excluded_quality": 1, "analysed": 4}


def test_group_by_split():
    table = group_by_split(toy_cohort())
    assert table["total"].to_dict() == {
        "normal": 2,
        "abnormal": 1,
        "mixed": 1,
        "MI": 1,
        "STTC": 0,
        "CD": 0,
        "HYP": 0,
    }


def test_table_one_describes_analysed_records_only():
    column = table_one(toy_cohort())["overall", "normal"]
    assert column["Records, n"] == "2"
    assert column["Patients, n"] == "1"
    assert column["Age, median (IQR)"] == "50 (45–55)"
    assert column["Female"] == "1 (50.0%)"
