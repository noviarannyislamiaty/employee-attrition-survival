import numpy as np
import pytest

from attrition_survival.data import (DEPARTMENTS, FEATURES, PROTECTED_ATTRIBUTES, TRUE_BETA, design_matrix,
                                     generate_hr_data, train_test_split_df)


def test_reproducible():
    a = generate_hr_data(n=300, seed=5)
    b = generate_hr_data(n=300, seed=5)
    assert a.equals(b)


def test_different_seeds_differ():
    assert not generate_hr_data(n=300, seed=5).equals(generate_hr_data(n=300, seed=6))


@pytest.mark.parametrize("col", ["employee_id", "department", "manager_changes", "pay_vs_band", "overtime",
                                 "promoted_last_2y", "engagement", "annual_salary", "gender", "age",
                                 "tenure_months", "left_company"])
def test_columns_present(hr_df, col):
    assert col in hr_df.columns


def test_censoring_present_and_reasonable(hr_df):
    assert 0.3 < hr_df.left_company.mean() < 0.7


def test_value_ranges(hr_df):
    assert hr_df.tenure_months.min() >= 1 and hr_df.tenure_months.max() <= 60
    assert hr_df.engagement.between(1, 5).all()
    assert hr_df.pay_vs_band.between(0.75, 1.25).all()
    assert set(hr_df.department) <= set(DEPARTMENTS)
    assert hr_df.employee_id.is_unique


@pytest.mark.parametrize("attr", PROTECTED_ATTRIBUTES)
def test_protected_attributes_not_features(hr_df, attr):
    X = design_matrix(hr_df)
    assert attr not in FEATURES
    assert attr not in X.columns


def test_design_matrix_ignores_protected(hr_df):
    a = design_matrix(hr_df)
    b = hr_df.copy(); b["gender"] = "M"; b["age"] = 30
    assert a.equals(design_matrix(b))


def test_design_matrix_columns(hr_df):
    X = design_matrix(hr_df)
    assert list(X.columns) == FEATURES
    assert X.filter(like="dept_").sum(axis=1).max() <= 1


def test_true_beta_complete():
    assert set(TRUE_BETA) == set(FEATURES)


def test_split_stratified(hr_df):
    tr, te = train_test_split_df(hr_df, 0.3, seed=1)
    assert len(tr) + len(te) == len(hr_df)
    assert set(tr.employee_id).isdisjoint(te.employee_id)
    assert abs(tr.left_company.mean() - te.left_company.mean()) < 0.01
    assert len(te) / len(hr_df) == pytest.approx(0.3, abs=0.01)


def test_ties_exist(hr_df):
    ev = hr_df[hr_df.left_company == 1].tenure_months
    assert ev.duplicated().any()
