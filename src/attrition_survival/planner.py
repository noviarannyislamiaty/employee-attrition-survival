"""Retention budget planner.

EVERYTHING in `DEFAULT_ASSUMPTIONS` is an ASSUMPTION, not an estimate from data:
intervention costs, assumed hazard multipliers and the replacement-cost rate are
placeholders that the client must replace with its own figures. The only model-based
input is each employee's predicted probability of leaving within the horizon.

Under proportional hazards, multiplying an employee's hazard by m turns their
survival S into S**m, so expected departures avoided = S**m - S.
The "pay_to_band" option uses the FITTED pay coefficient as its multiplier; this is
an associational estimate and is labelled model-implied (not causal).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Intervention:
    name: str
    cost: float | None              # fixed cost per employee (None => computed, see pay_to_band)
    hazard_multiplier: float | None  # ASSUMED effect (None => model-implied)
    eligibility: str = "all"         # "all", "overtime", "below_band", "no_promotion"
    label: str = "ASSUMPTION"


DEFAULT_ASSUMPTIONS = {
    "horizon_months": 12,
    "replacement_cost_rate": 0.33,  # ASSUMPTION: cost of a departure = 33% of annual salary
    "interventions": [
        Intervention("stay_interview_plus_development_plan", 400.0, 0.85, "all"),
        Intervention("overtime_relief_rota", 2500.0, 0.70, "overtime"),
        Intervention("career_path_review", 1200.0, 0.80, "no_promotion"),
        Intervention("pay_to_band", None, None, "below_band", "MODEL-IMPLIED (not causal)"),
    ],
}


def _eligible(df, rule):
    if rule == "all":
        return np.ones(len(df), dtype=bool)
    if rule == "overtime":
        return df["overtime"].to_numpy() == 1
    if rule == "below_band":
        return df["pay_vs_band"].to_numpy() < 1.0
    if rule == "no_promotion":
        return df["promoted_last_2y"].to_numpy() == 0
    raise ValueError(f"unknown eligibility rule {rule!r}")


def candidate_actions(risk_df: pd.DataFrame, model, assumptions=None) -> pd.DataFrame:
    """One row per (employee, eligible intervention) with cost and departures avoided."""
    a = assumptions or DEFAULT_ASSUMPTIONS
    h = a["horizon_months"]
    p = risk_df[f"p_leave_{h}m"].to_numpy()
    s = 1.0 - p
    rows = []
    pay_idx = model.feature_names.index("pay_vs_band_10pct") if "pay_vs_band_10pct" in model.feature_names else None
    for iv in a["interventions"]:
        mask = _eligible(risk_df, iv.eligibility)
        if not mask.any():
            continue
        sub = risk_df[mask]
        if iv.name == "pay_to_band":
            if pay_idx is None:
                continue
            gap = 1.0 - sub["pay_vs_band"].to_numpy()
            cost = sub["annual_salary"].to_numpy() * gap / sub["pay_vs_band"].to_numpy()
            mult = np.exp(model.coef_[pay_idx] * gap / 0.10)
        else:
            cost = np.full(len(sub), float(iv.cost))
            mult = np.full(len(sub), float(iv.hazard_multiplier))
        s_new = s[mask] ** mult
        avoided = s_new - s[mask]
        rows.append(pd.DataFrame({
            "employee_id": sub["employee_id"].to_numpy(), "intervention": iv.name,
            "label": iv.label, "cost": cost, "hazard_multiplier": mult,
            "p_leave_before": p[mask], "p_leave_after": 1 - s_new,
            "departures_avoided": avoided,
            "replacement_cost_saved": avoided * sub["annual_salary"].to_numpy() * a["replacement_cost_rate"],
        }))
    out = pd.concat(rows, ignore_index=True)
    out = out[out["cost"] > 0].copy()
    out["avoided_per_1k"] = out["departures_avoided"] / out["cost"] * 1000
    return out.sort_values("avoided_per_1k", ascending=False).reset_index(drop=True)


def plan_budget(actions: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Greedy allocation by departures-avoided per currency unit; max one action per employee."""
    if budget < 0:
        raise ValueError("budget must be non-negative")
    chosen, used, spent = [], set(), 0.0
    for row in actions.itertuples(index=False):
        if row.employee_id in used or spent + row.cost > budget:
            continue
        chosen.append(row._asdict())
        used.add(row.employee_id)
        spent += row.cost
    return pd.DataFrame(chosen, columns=actions.columns)


def budget_curve(actions: pd.DataFrame, budgets) -> pd.DataFrame:
    rows = []
    for b in budgets:
        plan = plan_budget(actions, b)
        spent = float(plan["cost"].sum()) if len(plan) else 0.0
        avoided = float(plan["departures_avoided"].sum()) if len(plan) else 0.0
        saved = float(plan["replacement_cost_saved"].sum()) if len(plan) else 0.0
        rows.append({"budget": b, "spent": spent, "employees_targeted": len(plan),
                     "expected_departures_avoided": avoided, "replacement_cost_saved": saved,
                     "net_benefit": saved - spent,
                     "cost_per_departure_avoided": spent / avoided if avoided > 0 else float("nan")})
    return pd.DataFrame(rows)
