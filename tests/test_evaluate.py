import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import evaluate as ev


def toy(n=400, shift=1.0, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 2 == 0
    return labels, rng.normal(size=n) + shift * labels


def test_ci_contains_estimate_and_shrinks_with_more_patients():
    widths = []
    for n in (100, 2000):
        labels, scores = toy(n)
        low, high = ev.bootstrap_ci(roc_auc_score, labels, scores, np.arange(n), 200)
        assert low < roc_auc_score(labels, scores) < high
        widths.append(high - low)
    assert widths[1] < widths[0] / 2


def test_repeated_records_of_one_patient_do_not_shrink_the_ci():
    labels, scores = toy(100)
    patients = np.arange(100)
    once = ev.bootstrap_ci(roc_auc_score, labels, scores, patients, 200)
    copied = ev.bootstrap_ci(
        roc_auc_score, np.tile(labels, 5), np.tile(scores, 5), np.tile(patients, 5), 200
    )
    assert copied == pytest.approx(once)


def test_shuffled_labels_give_half():
    labels, scores = toy(1000, shift=3)
    assert ev.shuffled_auroc(labels, scores) == pytest.approx(0.5, abs=0.02)


def test_subgroup_auroc_handles_groups_without_both_classes():
    labels = pd.Series([True, False, True, False, True])
    scores = pd.Series([2.0, 1.0, 2.0, 1.0, 3.0])
    groups = pd.Series(["a", "a", "a", "a", "b"])
    table = ev.subgroup_auroc(scores, labels, groups, pd.Series(range(5)), 50)
    assert table.loc["a", "AUROC"] == 1.0
    assert np.isnan(table.loc["b", "AUROC"])


def test_evaluate_keeps_mixed_records_apart(tmp_path):
    cohort = pd.DataFrame({"group": ["normal"] * 20 + ["abnormal"] * 20 + ["mixed"] * 20})
    cohort["patient_id"] = range(60)
    cohort["is_strict_normal"] = cohort["group"] == "normal"
    cohort["is_abnormal"] = cohort["group"] == "abnormal"
    for name in ("MI", "STTC", "CD", "HYP"):
        cohort[name] = cohort["group"] != "normal"
    scores = pd.Series(np.repeat([1.0, 2.0, 0.0], 20))
    results = ev.evaluate(scores, cohort, "toy", "val", 20)
    auroc = results[results["metric"] == "AUROC"].set_index("comparison")
    assert auroc.loc["any abnormal", ["value", "n_abnormal"]].tolist() == [1.0, 20]
    assert auroc.loc["MI", "n_abnormal"] == 20
    assert auroc.loc["NORM + another class", "value"] == 0.0

    path = tmp_path / "results.csv"
    ev.save_results(results, path)
    ev.save_results(results, path)
    assert len(pd.read_csv(path)) == len(results)


def test_flag_rate():
    result = ev.flag_rate(pd.Series([True, False, False, False] * 50), pd.Series(range(200)), 200)
    assert result["rate"] == 0.25
    assert result["ci_low"] < 0.25 < result["ci_high"]


def test_same_age_auroc_removes_an_age_effect():
    rng = np.random.default_rng(0)
    age = rng.uniform(20, 90, 6000)
    labels = rng.uniform(size=6000) < (age - 10) / 100  # older patients are abnormal more often
    only_age = age + rng.normal(size=6000)
    assert roc_auc_score(labels, only_age) > 0.65
    assert ev.same_age_auroc(labels, np.c_[only_age, age]) == pytest.approx(0.5, abs=0.04)
    real = only_age + 100 * labels
    assert ev.same_age_auroc(labels, np.c_[real, age]) == 1.0


def test_predictive_values_by_hand():
    # 1,000 people, 10% abnormal: 40 true and 45 false alarms; 855 true and 60 false negatives.
    values = ev.predictive_values(0.4, 0.05, 0.1)
    assert values["PPV"] == pytest.approx(40 / 85)
    assert values["NPV"] == pytest.approx(855 / 915)


def test_beat_part_error_finds_the_right_part():
    error = np.zeros((3, 1000, 12))
    peaks = [np.array([200, 500])] * 3
    error[0, 198:203] = 1  # QRS
    error[1, 520:535] = 1  # ST-T
    error[2, 180:190] = 1  # P
    assert ev.beat_part_error(error, peaks).idxmax(axis=1).tolist() == ["QRS", "ST-T", "P"]
