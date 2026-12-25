"""FastAPI service: survival curve and flight risk for an employee profile."""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from .cox import CoxPH
from .data import DEPARTMENTS, design_matrix
from .risk import top_drivers


class EmployeeProfile(BaseModel):
    # extra="forbid": protected attributes such as gender/age are rejected (HTTP 422).
    model_config = ConfigDict(extra="forbid")
    department: Literal[tuple(DEPARTMENTS)]  # type: ignore[valid-type]
    manager_changes: int = Field(ge=0, le=10)
    pay_vs_band: float = Field(ge=0.5, le=1.5, description="pay / band midpoint")
    overtime: int = Field(ge=0, le=1)
    promoted_last_2y: int = Field(ge=0, le=1)
    engagement: float = Field(ge=1.0, le=5.0)
    current_tenure_months: float = Field(0.0, ge=0, le=600)
    horizon_months: int = Field(60, ge=1, le=120)


def create_app(model: CoxPH) -> FastAPI:
    app = FastAPI(title="Quillfield Logistics (fictional) - Attrition Survival API", version="1.0.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "features": model.feature_names}

    @app.get("/model/hazard-ratios")
    def hazard_ratios():
        return {n: float(h) for n, h in zip(model.feature_names, np.exp(model.coef_))}

    @app.post("/survival")
    def survival(p: EmployeeProfile):
        row = pd.DataFrame([p.model_dump()])
        X = design_matrix(row).to_numpy()
        t0 = p.current_tenure_months
        times = np.arange(0, p.horizon_months + 1, dtype=float)
        S_abs = model.predict_survival(X, t0 + times)[0]
        S_t0 = model.predict_survival(X, [t0])[0][0]
        S_cond = S_abs / S_t0 if S_t0 > 0 else np.zeros_like(S_abs)
        def leave(h):
            return float(model.predict_conditional_leave_prob(X, [t0], h)[0])
        return {
            "months_from_now": times.tolist(),
            "survival": [round(float(v), 6) for v in S_cond],
            "p_leave_6m": leave(6), "p_leave_12m": leave(12),
            "relative_hazard": float(model.predict_partial_hazard(X)[0]),
            "top_risk_drivers": [{"feature": f, "log_hazard_contribution": c} for f, c in top_drivers(model, X[0])],
            "note": "Conditional on being employed at current_tenure_months. Baseline hazard is flat beyond "
                    "the longest observed tenure in training data (extrapolation).",
        }

    return app
