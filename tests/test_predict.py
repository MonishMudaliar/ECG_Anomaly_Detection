import io

import numpy as np
import pandas as pd
import pytest

from src import predict as pr
from src.data import LEADS, ROOT

SAMPLE = pr.SAMPLES_DIR / "16046.csv"


def as_csv(table):
    return io.StringIO(table.to_csv(index=False))


def test_csv_columns_can_be_in_any_order_and_case():
    table = pd.read_csv(SAMPLE)
    shuffled = table[list(LEADS)[::-1]].rename(columns=str.lower).assign(time=range(1000))
    np.testing.assert_array_equal(pr.read_ecg_csv(as_csv(shuffled)), pr.read_ecg_csv(SAMPLE))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.drop(columns="V3"), "V3"),
        (lambda t: t.iloc[:500], "found 500"),
        (lambda t: t * 1000, "µV"),
        (lambda t: t.assign(V1="x"), "not numbers"),
        (lambda t: t.assign(V1=0.0), "flat"),
        (lambda t: t.iloc[:, :0], "could not be read"),
    ],
)
def test_bad_files_are_refused_with_a_reason(change, message):
    with pytest.raises(ValueError, match=message):
        pr.read_ecg_csv(as_csv(change(pd.read_csv(SAMPLE))))


def test_app_scores_match_the_evaluation():
    """The app must reproduce the scores recorded in Phase 4."""
    recorded = pd.read_csv(ROOT / "reports" / "final_scores.csv", index_col="ecg_id")["autoencoder"]
    detector = pr.Detector.load()
    flagged = {}
    for ecg_id in pr.SAMPLES:
        result = detector.predict(pr.read_ecg_csv(pr.SAMPLES_DIR / f"{ecg_id}.csv"))
        assert result.score == pytest.approx(recorded[ecg_id], rel=1e-3)
        flagged[ecg_id] = result.flagged
    assert [i for i, value in flagged.items() if not value] == [694, 21017]


def test_app_runs_without_errors():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.metric[2].value == "Not flagged"
    app.sidebar.selectbox[0].select(16046).run()
    assert not app.exception
    assert app.metric[2].value == "Flagged"
    app.sidebar.radio[0].set_value("Upload a CSV").run()
    assert not app.exception
    assert "Upload a CSV" in app.info[0].value
