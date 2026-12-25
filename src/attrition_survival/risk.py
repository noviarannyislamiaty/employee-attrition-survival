"""Flight-risk scoring for currently employed (right-censored) staff."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import design_matrix


def flight_risk_table(model, df: pd.DataFrame, horizons=(6, 12)) -> pd.DataFrame:
    """Conditional probability of leaving within each horizon, given current tenure.

    Only active employees (left_company == 0) are scored. Output is sorted by the
    longest-horizon risk and includes a risk tier. Protected attributes are not used.
    """
    active = df[df["left_company"] == 0].copy()
    X = design_matrix(active).to_numpy()
    for h in horizons:
        active[f"p_leave_{h}m"] = model.predict_conditional_leave_prob(X, active["tenure_months"].to_numpy(), h)
    active["relative_hazard"] = model.predict_partial_hazard(X)
    key = f"p_leave_{max(horizons)}m"
    active["risk_tier"] = pd.cut(active[key], bins=[-0.01, 0.15, 0.30, 1.0], labels=["low", "medium", "high"]).astype(str)
    active = active.sort_values(key, ascending=False).reset_index(drop=True)
    active.insert(0, "rank", np.arange(1, len(active) + 1))
    cols = ["rank", "employee_id", "department", "tenure_months", "manager_changes", "pay_vs_band",
            "overtime", "promoted_last_2y", "engagement", "annual_salary", "relative_hazard"] + \
           [f"p_leave_{h}m" for h in horizons] + ["risk_tier"]
    return active[cols]


def top_drivers(model, row_features: np.ndarray, top: int = 3):
    """Features that push this employee's hazard up the most, relative to the average employee."""
    contrib = (np.asarray(row_features, dtype=float) - model.mean_) * model.coef_
    order = np.argsort(-contrib)
    return [(model.feature_names[i], float(contrib[i])) for i in order[:top] if contrib[i] > 0]
