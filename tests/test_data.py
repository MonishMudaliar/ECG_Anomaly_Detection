import numpy as np
import pandas as pd
import pytest

from src import data

STATEMENTS = pd.DataFrame(
    {
        "diagnostic": [1.0, 1.0, 1.0, np.nan],
        "diagnostic_class": ["NORM", "MI", "STTC", np.nan],
    },
    index=["NORM", "IMI", "NST_", "SR"],
)
needs_data = pytest.mark.skipif(
    not (data.RAW_DIR / "scp_statements.csv").exists(), reason="PTB-XL is not downloaded"
)


@pytest.mark.parametrize(
    ("codes", "group"),
    [
        ("{'NORM': 100.0, 'SR': 0.0}", "normal"),
        ("{'IMI': 35.0}", "abnormal"),
        ("{'NORM': 80.0, 'IMI': 15.0}", "mixed"),
        ("{'NORM': 80.0, 'NST_': 0.0}", "mixed"),  # likelihood 0 still counts
        ("{'SR': 0.0}", "no_class"),
        ("{}", "no_class"),
    ],
)
def test_label_groups(codes, group):
    row = data.add_labels(pd.DataFrame({"scp_codes": [codes]}), STATEMENTS).iloc[0]
    assert row["group"] == group
    assert row["is_strict_normal"] == (group == "normal")
    assert row["is_abnormal"] == (group == "abnormal")


def test_test_fold_is_guarded():
    df = pd.DataFrame({"strat_fold": range(1, 11)})
    with pytest.raises(PermissionError):
        data.get_split(df, "test")
    assert data.get_split(df, "test", final=True)["strat_fold"].tolist() == [10]
    assert data.get_split(df, "train")["strat_fold"].tolist() == list(range(1, 9))
    assert data.get_split(df, "val")["strat_fold"].tolist() == [9]
    with pytest.raises(ValueError):
        data.get_split(df, "tets")


@needs_data
def test_no_patient_in_two_splits():
    df = data.load_metadata()
    assert len(df) == 21_799
    assert df.groupby("patient_id")["split"].nunique().max() == 1


@needs_data
def test_real_record_loads():
    # load_record itself checks lead names, lead order and sampling rate.
    record = data.load_record(data.load_metadata()["filename_lr"].iloc[0])
    assert record.shape == (1000, 12)
    assert record.dtype == np.float32
    assert np.isfinite(record).all()
