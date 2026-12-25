import numpy as np
import pandas as pd
import pytest

from attrition_survival.planner import (DEFAULT_ASSUMPTIONS, Intervention, budget_curve, candidate_actions,
                                        plan_budget)
from attrition_survival.risk import flight_risk_table, top_drivers


@pytest.fixture(scope="module")
def risk(hr_model, hr_df):
    return flight_risk_table(hr_model, hr_df)


@pytest.fixture(scope="module")
def actions(risk, hr_model):
    return candidate_actions(risk, hr_model)


def test_only_active_employees(risk, hr_df):
    assert len(risk) == int((hr_df.left_company == 0).sum())
    assert set(risk.employee_id) <= set(hr_df[hr_df.left_company == 0].employee_id)


@pytest.mark.parametrize("col", ["p_leave_6m", "p_leave_12m"])
def test_probabilities_valid(risk, col):
    assert risk[col].between(0, 1).all()


def test_12m_at_least_6m(risk):
    assert (risk.p_leave_12m >= risk.p_leave_6m - 1e-12).all()


def test_sorted_and_ranked(risk):
    assert risk.p_leave_12m.is_monotonic_decreasing
    assert risk["rank"].tolist() == list(range(1, len(risk) + 1))


def test_risk_tiers(risk):
    assert set(risk.risk_tier) <= {"low", "medium", "high"}
    assert (risk[risk.risk_tier == "high"].p_leave_12m > 0.30).all()


def test_no_protected_columns_in_risk_list(risk):
    assert "gender" not in risk.columns and "age" not in risk.columns


def test_top_drivers_positive(hr_model, hr_df):
    from attrition_survival.data import design_matrix
    X = design_matrix(hr_df.head(1)).to_numpy()[0]
    d = top_drivers(hr_model, X, top=3)
    assert len(d) <= 3 and all(c > 0 for _, c in d)


def test_actions_nonnegative_avoided(actions):
    assert (actions.departures_avoided >= -1e-12).all()
    assert (actions.p_leave_after <= actions.p_leave_before + 1e-12).all()


def test_actions_sorted_by_efficiency(actions):
    assert actions.avoided_per_1k.is_monotonic_decreasing


@pytest.mark.parametrize("name,rule", [("overtime_relief_rota", "overtime"), ("pay_to_band", "below_band"),
                                       ("career_path_review", "no_promotion")])
def test_eligibility_respected(actions, risk, name, rule):
    ids = set(actions[actions.intervention == name].employee_id)
    sub = risk[risk.employee_id.isin(ids)]
    if rule == "overtime":
        assert (sub.overtime == 1).all()
    elif rule == "below_band":
        assert (sub.pay_vs_band < 1).all()
    else:
        assert (sub.promoted_last_2y == 0).all()


def test_pay_to_band_is_model_implied(actions):
    pay = actions[actions.intervention == "pay_to_band"]
    assert len(pay) > 0
    assert (pay.label.str.contains("MODEL-IMPLIED")).all()
    assert (pay.hazard_multiplier < 1).all()


def test_ps_under_ph_formula(actions):
    row = actions[actions.intervention == "stay_interview_plus_development_plan"].iloc[0]
    s = 1 - row.p_leave_before
    assert row.departures_avoided == pytest.approx(s ** 0.85 - s)


@pytest.mark.parametrize("budget", [0, 1000, 10000, 50000, 123456])
def test_plan_within_budget(actions, budget):
    plan = plan_budget(actions, budget)
    assert plan.cost.sum() <= budget + 1e-9
    assert plan.employee_id.is_unique


def test_budget_curve_monotone(actions):
    curve = budget_curve(actions, [0, 20000, 40000, 80000])
    assert curve.expected_departures_avoided.is_monotonic_increasing
    assert curve.expected_departures_avoided.iloc[0] == 0


def test_negative_budget_raises(actions):
    with pytest.raises(ValueError):
        plan_budget(actions, -1)


def test_no_effect_intervention_avoids_nothing(risk, hr_model):
    a = {"horizon_months": 12, "replacement_cost_rate": 0.3,
         "interventions": [Intervention("placebo", 100.0, 1.0, "all")]}
    acts = candidate_actions(risk, hr_model, a)
    assert np.allclose(acts.departures_avoided, 0)


def test_unknown_eligibility(risk, hr_model):
    a = {"horizon_months": 12, "replacement_cost_rate": 0.3,
         "interventions": [Intervention("x", 100.0, 0.9, "astrology")]}
    with pytest.raises(ValueError):
        candidate_actions(risk, hr_model, a)


def test_stronger_effect_avoids_more(risk, hr_model):
    def total(m):
        a = {"horizon_months": 6, "replacement_cost_rate": 0.3,
             "interventions": [Intervention("x", 100.0, m, "all")]}
        return candidate_actions(risk, hr_model, a).departures_avoided.sum()
    assert total(0.5) > total(0.8) > total(0.95)


def test_default_assumptions_labelled():
    assert all(iv.label in ("ASSUMPTION", "MODEL-IMPLIED (not causal)") for iv in DEFAULT_ASSUMPTIONS["interventions"])
