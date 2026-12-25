"""Synthetic HR data for Quillfield Logistics (fictional) with known true hazard ratios.

Event times follow a Weibull proportional-hazards model:
    S(t | x) = exp(-(t / scale) ** shape * exp(x @ beta))
so the true hazard ratio of every model feature is known exactly.
Tenure is measured in whole months (ties are therefore present, as in real HR data).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLIENT = "Quillfield Logistics (fictional)"
DEPARTMENTS = ["Operations", "Warehouse", "Sales", "IT", "Finance"]
REFERENCE_DEPARTMENT = "Operations"

# Features the model may use (no protected attributes).
NUMERIC_FEATURES = [
    "manager_changes",
    "pay_vs_band_10pct",
    "overtime",
    "promoted_last_2y",
    "engagement",
]
DEPT_FEATURES = [f"dept_{d}" for d in DEPARTMENTS if d != REFERENCE_DEPARTMENT]
FEATURES = NUMERIC_FEATURES + DEPT_FEATURES

# Protected attributes: generated only so a fairness audit can be run; never model inputs.
PROTECTED_ATTRIBUTES = ["gender", "age"]

TRUE_HAZARD_RATIOS = {
    "manager_changes": 1.25,      # per manager change in the last 2 years
    "pay_vs_band_10pct": 0.78,    # per +10% of pay relative to band midpoint
    "overtime": 1.80,             # sustained high overtime
    "promoted_last_2y": 0.60,     # promoted within last 2 years
    "engagement": 0.70,           # per +1 point engagement score (1-5), centred at 3
    "dept_Warehouse": 1.40,
    "dept_Sales": 1.20,
    "dept_IT": 0.90,
    "dept_Finance": 0.80,
}
TRUE_BETA = {k: float(np.log(v)) for k, v in TRUE_HAZARD_RATIOS.items()}

WEIBULL_SHAPE = 1.15
WEIBULL_SCALE = 42.0  # months
BASE_SALARY = {"Operations": 52000, "Warehouse": 41000, "Sales": 58000, "IT": 78000, "Finance": 70000}


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build model features from raw HR columns. Protected attributes are never used."""
    out = pd.DataFrame(index=df.index)
    out["manager_changes"] = df["manager_changes"].astype(float)
    out["pay_vs_band_10pct"] = (df["pay_vs_band"].astype(float) - 1.0) / 0.10
    out["overtime"] = df["overtime"].astype(float)
    out["promoted_last_2y"] = df["promoted_last_2y"].astype(float)
    out["engagement"] = df["engagement"].astype(float) - 3.0
    for d in DEPARTMENTS:
        if d == REFERENCE_DEPARTMENT:
            continue
        out[f"dept_{d}"] = (df["department"] == d).astype(float)
    return out[FEATURES]


def generate_hr_data(n: int = 3000, seed: int = 2026, max_followup: int = 60,
                     extra_censor_rate: float = 0.004) -> pd.DataFrame:
    """Generate synthetic, right-censored employee tenure data.

    Censoring: each employee was hired uniformly within the last `max_followup` months
    (administrative censoring at the snapshot date) plus independent exponential
    censoring (internal transfers, data-system migration).
    """
    rng = np.random.default_rng(seed)
    dept = rng.choice(DEPARTMENTS, size=n, p=[0.30, 0.28, 0.18, 0.12, 0.12])
    manager_changes = rng.poisson(0.9, size=n).clip(0, 5)
    pay_vs_band = np.clip(rng.normal(0.98, 0.09, size=n), 0.75, 1.25).round(3)
    overtime = (rng.random(n) < np.where(dept == "Warehouse", 0.40, 0.22)).astype(int)
    promoted = (rng.random(n) < 0.18).astype(int)
    engagement = np.clip(rng.normal(3.4, 0.8, size=n) - 0.3 * overtime, 1.0, 5.0).round(1)
    gender = rng.choice(["F", "M", "X"], size=n, p=[0.46, 0.52, 0.02])
    age = np.clip(rng.normal(36, 9, size=n), 19, 64).round().astype(int)
    salary = (np.array([BASE_SALARY[d] for d in dept]) * pay_vs_band
              * rng.lognormal(0, 0.05, size=n)).round(-2)

    raw = pd.DataFrame({
        "employee_id": [f"QL{i:05d}" for i in range(1, n + 1)],
        "department": dept,
        "manager_changes": manager_changes,
        "pay_vs_band": pay_vs_band,
        "overtime": overtime,
        "promoted_last_2y": promoted,
        "engagement": engagement,
        "annual_salary": salary,
        "gender": gender,
        "age": age,
    })
    X = design_matrix(raw).to_numpy()
    beta = np.array([TRUE_BETA[f] for f in FEATURES])
    lp = X @ beta
    u = rng.random(n)
    t_event = WEIBULL_SCALE * (-np.log(u) / np.exp(lp)) ** (1.0 / WEIBULL_SHAPE)
    followup = rng.uniform(1, max_followup, size=n)
    other_censor = rng.exponential(1.0 / extra_censor_rate, size=n)
    c = np.minimum(followup, other_censor)
    observed = np.minimum(t_event, c)
    event = (t_event <= c).astype(int)
    raw["tenure_months"] = np.maximum(1, np.ceil(observed)).astype(int)
    raw["left_company"] = event
    raw["true_linear_predictor"] = lp
    return raw


def train_test_split_df(df: pd.DataFrame, test_size: float = 0.3, seed: int = 7):
    """Stratified (by event) random split."""
    rng = np.random.default_rng(seed)
    test_idx = []
    for _, g in df.groupby("left_company"):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        test_idx.extend(idx[: int(round(len(idx) * test_size))])
    test_mask = df.index.isin(test_idx)
    return df[~test_mask].copy(), df[test_mask].copy()
