"""End-to-end pipeline used by demo.py."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from . import plots
from .cox import CoxPH
from .data import (CLIENT, FEATURES, PROTECTED_ATTRIBUTES, TRUE_HAZARD_RATIOS, design_matrix,
                   generate_hr_data, train_test_split_df)
from .km import KaplanMeier, logrank_test
from .metrics import harrell_c
from .ph_check import schoenfeld_test
from .planner import DEFAULT_ASSUMPTIONS, budget_curve, candidate_actions, plan_budget
from .risk import flight_risk_table

LABELS = {
    "manager_changes": "Manager changes (per change)",
    "pay_vs_band_10pct": "Pay vs band (per +10%)",
    "overtime": "High overtime (yes)",
    "promoted_last_2y": "Promoted in last 2 years",
    "engagement": "Engagement score (per +1)",
    "dept_Warehouse": "Dept: Warehouse vs Ops",
    "dept_Sales": "Dept: Sales vs Ops",
    "dept_IT": "Dept: IT vs Ops",
    "dept_Finance": "Dept: Finance vs Ops",
}


def fairness_audit(risk: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Protected attributes are NOT features; here they are only joined back to audit outcomes."""
    m = risk.merge(df[["employee_id"] + PROTECTED_ATTRIBUTES], on="employee_id")
    m["age_band"] = pd.cut(m["age"], [0, 29, 44, 200], labels=["<30", "30-44", "45+"]).astype(str)
    out = {"protected_attributes_excluded_from_features": PROTECTED_ATTRIBUTES,
           "features_used": FEATURES, "high_risk_rate_by_group": {}}
    for col in ("gender", "age_band"):
        g = m.groupby(col)["risk_tier"].apply(lambda s: float((s == "high").mean()))
        n = m.groupby(col).size()
        out["high_risk_rate_by_group"][col] = {k: {"n": int(n[k]), "high_risk_rate": round(v, 4)} for k, v in g.items()}
    return out


def run(data_dir="data", out_dir="outputs", n=3000, seed=2026, verbose=True):
    t_start = time.time()
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    log = (lambda *a: print(*a)) if verbose else (lambda *a: None)

    data_path = os.path.join(data_dir, "quillfield_hr_snapshot.csv")
    df = generate_hr_data(n=n, seed=seed)
    df.drop(columns=["true_linear_predictor"]).to_csv(data_path, index=False)
    log(f"[{CLIENT}] {len(df)} employees, {int(df.left_company.sum())} departures "
        f"({df.left_company.mean():.1%}), {int((df.left_company == 0).sum())} right-censored (still employed)")

    # Kaplan-Meier + log-rank
    km_all = KaplanMeier().fit(df.tenure_months, df.left_company)
    km_all.table().to_csv(os.path.join(out_dir, "km_overall.csv"), index=False)
    km_rows, lr_rows = [], []
    for col in ("department", "overtime", "promoted_last_2y"):
        lr = logrank_test(df.tenure_months, df.left_company, df[col])
        lr_rows.append({"segment": col, "chi2": lr.statistic, "df": lr.df, "p_value": lr.p_value})
        for lev, sub in df.groupby(col):
            km = KaplanMeier().fit(sub.tenure_months, sub.left_company)
            km_rows.append({"segment": col, "level": lev, "n": len(sub), "median_tenure": km.median_survival(),
                            "S_12m": float(km.predict(12)[0]), "S_24m": float(km.predict(24)[0])})
    km_seg = pd.DataFrame(km_rows); km_seg.to_csv(os.path.join(out_dir, "km_by_segment.csv"), index=False)
    lr_df = pd.DataFrame(lr_rows); lr_df.to_csv(os.path.join(out_dir, "logrank_tests.csv"), index=False)
    log(f"Overall median tenure-to-exit: {km_all.median_survival():.0f} months; S(12)={km_all.predict(12)[0]:.3f}")
    log(lr_df.round(4).to_string(index=False))

    # Cox model: train / holdout
    train, test = train_test_split_df(df, 0.3, seed=7)
    Xtr, Xte = design_matrix(train).to_numpy(), design_matrix(test).to_numpy()
    cox = CoxPH().fit(Xtr, train.tenure_months, train.left_company, FEATURES)
    summ = cox.summary()
    summ["true_hr"] = [TRUE_HAZARD_RATIOS[f] for f in FEATURES]
    summ["true_hr_in_ci"] = (summ.hr_lower <= summ.true_hr) & (summ.true_hr <= summ.hr_upper)
    summ.to_csv(os.path.join(out_dir, "cox_summary.csv"))
    cox.save(os.path.join(out_dir, "cox_model.json"))
    c_train = harrell_c(train.tenure_months, train.left_company, cox.predict_log_partial_hazard(Xtr))
    c_test = harrell_c(test.tenure_months, test.left_company, cox.predict_log_partial_hazard(Xte))
    c_oracle = harrell_c(test.tenure_months, test.left_company, test.true_linear_predictor)
    log(f"Cox converged={cox.converged_} in {cox.n_iter_} Newton steps; LR chi2={cox.lr_stat_:.1f} (p={cox.lr_p_:.1e})")
    log(summ[["hazard_ratio", "hr_lower", "hr_upper", "true_hr", "true_hr_in_ci"]].round(3).to_string())
    log(f"Harrell's C: train={c_train:.4f}  holdout={c_test:.4f}  (oracle with true risk on holdout={c_oracle:.4f})")

    ph = schoenfeld_test(cox, "rank")
    ph.to_csv(os.path.join(out_dir, "ph_check_schoenfeld.csv"))
    log(f"PH check (scaled Schoenfeld vs rank(time)): global p={ph.loc['GLOBAL', 'p']:.3f}; "
        f"min per-covariate p={ph.drop('GLOBAL').p.min():.3f}")

    # Refit on all data for operational scoring
    cox_full = CoxPH().fit(design_matrix(df).to_numpy(), df.tenure_months, df.left_company, FEATURES)
    cox_full.save(os.path.join(out_dir, "cox_model_full.json"))
    risk = flight_risk_table(cox_full, df)
    risk.to_csv(os.path.join(out_dir, "flight_risk_list.csv"), index=False)
    risk.head(25).to_csv(os.path.join(out_dir, "flight_risk_top25.csv"), index=False)
    tiers = risk.risk_tier.value_counts().to_dict()
    exp6, exp12 = float(risk.p_leave_6m.sum()), float(risk.p_leave_12m.sum())
    log(f"Active employees scored: {len(risk)}; expected departures next 6m={exp6:.1f}, 12m={exp12:.1f}; tiers={tiers}")

    # Budget planner
    actions = candidate_actions(risk, cox_full, DEFAULT_ASSUMPTIONS)
    budgets = list(range(0, 300001, 25000))
    curve = budget_curve(actions, budgets)
    curve.to_csv(os.path.join(out_dir, "budget_curve.csv"), index=False)
    plan = plan_budget(actions, 100000)
    plan.to_csv(os.path.join(out_dir, "retention_plan_100k.csv"), index=False)
    log("Budget curve (12-month horizon, ASSUMED effects):")
    log(curve[["budget", "spent", "employees_targeted", "expected_departures_avoided", "net_benefit"]].round(1).to_string(index=False))

    fair = fairness_audit(risk, df)
    with open(os.path.join(out_dir, "fairness_audit.json"), "w") as f:
        json.dump(fair, f, indent=2)

    # Charts
    plots.plot_km_segments(df, os.path.join(out_dir, "km_curves_by_segment.png"))
    plots.plot_forest(cox.summary(), TRUE_HAZARD_RATIOS, os.path.join(out_dir, "hazard_ratio_forest.png"), LABELS)
    prof = pd.DataFrame([
        dict(department="Finance", manager_changes=0, pay_vs_band=1.08, overtime=0, promoted_last_2y=1, engagement=4.3),
        dict(department="Operations", manager_changes=1, pay_vs_band=0.98, overtime=0, promoted_last_2y=0, engagement=3.4),
        dict(department="Warehouse", manager_changes=2, pay_vs_band=0.90, overtime=1, promoted_last_2y=0, engagement=2.8),
    ])
    plots.plot_individual_curves(cox_full, design_matrix(prof).to_numpy(),
                                 ["Low risk: Finance, promoted, engaged", "Typical: Operations",
                                  "High risk: Warehouse, overtime, 2 mgr changes, 10% under band"],
                                 os.path.join(out_dir, "individual_survival_curves.png"))
    plots.plot_budget_curve(curve, os.path.join(out_dir, "retention_budget_curve.png"))

    metrics = {
        "client": CLIENT, "n_employees": len(df), "n_departures": int(df.left_company.sum()),
        "censoring_rate": float(1 - df.left_company.mean()),
        "km_median_tenure_months": km_all.median_survival(), "km_S_12m": float(km_all.predict(12)[0]),
        "cox_converged": bool(cox.converged_), "cox_newton_iterations": int(cox.n_iter_),
        "c_index_train": c_train, "c_index_holdout": c_test, "c_index_holdout_oracle": c_oracle,
        "true_hr_covered_by_95ci": int(summ.true_hr_in_ci.sum()), "n_coefficients": len(FEATURES),
        "ph_global_p": float(ph.loc["GLOBAL", "p"]),
        "active_employees": len(risk), "expected_departures_6m": exp6, "expected_departures_12m": exp12,
        "risk_tiers": tiers,
        "plan_100k": {"employees": len(plan), "spent": float(plan.cost.sum()),
                      "departures_avoided": float(plan.departures_avoided.sum()),
                      "replacement_cost_saved": float(plan.replacement_cost_saved.sum()),
                      "intervention_mix": {k: int(v) for k, v in plan.intervention.value_counts().items()}},
        "runtime_seconds": round(time.time() - t_start, 2),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    log(f"Plan @ 100k: {metrics['plan_100k']}")
    log(f"Fairness: high-risk rate by gender {fair['high_risk_rate_by_group']['gender']}")
    log(f"Done in {metrics['runtime_seconds']} s. Outputs in {out_dir}/")
    return metrics
