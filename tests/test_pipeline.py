import json
import os

import pytest

from attrition_survival.pipeline import run


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    base = tmp_path_factory.mktemp("run")
    m = run(str(base / "data"), str(base / "outputs"), n=1200, seed=3, verbose=False)
    return base, m


@pytest.mark.parametrize("fname", [
    "km_overall.csv", "km_by_segment.csv", "logrank_tests.csv", "cox_summary.csv", "cox_model.json",
    "ph_check_schoenfeld.csv", "flight_risk_list.csv", "flight_risk_top25.csv", "budget_curve.csv",
    "retention_plan_100k.csv", "fairness_audit.json", "metrics.json",
    "km_curves_by_segment.png", "hazard_ratio_forest.png", "individual_survival_curves.png",
    "retention_budget_curve.png",
])
def test_outputs_written(result, fname):
    base, _ = result
    path = base / "outputs" / fname
    assert path.exists() and path.stat().st_size > 100


def test_data_written(result):
    base, _ = result
    assert (base / "data" / "quillfield_hr_snapshot.csv").exists()


def test_metrics_sane(result):
    _, m = result
    assert m["cox_converged"]
    assert 0.55 < m["c_index_holdout"] < 0.85
    assert m["plan_100k"]["spent"] <= 100000
    assert m["runtime_seconds"] < 120


def test_fairness_report(result):
    base, _ = result
    f = json.load(open(base / "outputs" / "fairness_audit.json"))
    assert set(f["protected_attributes_excluded_from_features"]) == {"gender", "age"}
    assert "gender" not in f["features_used"]
    assert "gender" in f["high_risk_rate_by_group"]


def test_csv_data_has_no_true_lp(result):
    base, _ = result
    head = open(base / "data" / "quillfield_hr_snapshot.csv").readline()
    assert "true_linear_predictor" not in head
