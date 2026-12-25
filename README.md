# Employee Attrition Survival Analysis & Retention Planner

**Client (fictional):** Quillfield Logistics (fictional), a mid-sized logistics company with about 3,000 staff across Operations, Warehouse, Sales, IT and Finance. All data in this repository is **synthetic**.

## Client problem

HR could see that people were leaving, especially in the warehouse, but they could not answer:

1. *How long* do employees typically stay, and which segments churn faster?
2. *Which drivers* (manager churn, pay below band, overtime, no promotion, low engagement) actually raise the risk of leaving, and by how much?
3. *Who* among current staff is most likely to leave in the next 6 or 12 months?
4. *What would a retention budget buy?* How many departures could it avoid, at what cost?

Half of the employees are still employed (right-censored), so plain classification or average-tenure numbers are biased. This is a survival-analysis problem.

## Solution

A small Python package (`src/attrition_survival/`) that implements the survival methods **from scratch in NumPy/SciPy** (`lifelines` was not available), then validates them against textbook values and `statsmodels` in the test suite.

| Component | What it does | Validated against |
|---|---|---|
| `km.py` Kaplan-Meier | product-limit estimator, Greenwood SE, log-log or plain 95% CI, median | Gehan 6-MP textbook table (S and SE to 3 dp); `statsmodels SurvfuncRight` (exact) |
| `km.py` log-rank | k-sample Mantel-Haenszel test with full covariance | Gehan textbook chi2 = 16.79; `statsmodels survdiff` (exact) |
| `cox.py` Cox PH | Newton-Raphson on Breslow partial likelihood with step halving, SEs from observed information, HRs with CIs, LR test, Breslow baseline hazard, individual and conditional survival, optional ridge | Gehan textbook Breslow coef 1.509 (SE 0.410); `statsmodels PHReg(ties="breslow")` params, SEs, log-likelihood, baseline hazard (to 1e-7) |
| `metrics.py` Harrell's C | concordance index with tie handling | brute-force O(n^2) implementation |
| `ph_check.py` | scaled Schoenfeld residuals, Grambsch-Therneau style per-covariate and global chi2 test (rank/log/identity/KM time transforms) | passes on PH data, detects a simulated crossing-hazards covariate (p < 0.001) |
| `risk.py` | 6/12-month flight risk **conditional on current tenure**: P(leave by t0+h given still employed at t0) | consistency with the survival-ratio formula |
| `planner.py` | retention budget planner: greedy allocation by expected departures avoided per dollar, max one action per employee | budget limits, monotonicity, PH algebra S -> S^m |
| `api.py` | FastAPI `POST /survival` returns the survival curve and 6/12-month risk for a profile | `TestClient` |
| `plots.py` | KM curves, hazard-ratio forest plot, individual curves, budget curve (PNG, Agg) | rendered in tests |

### Synthetic data with known truth

`data.py` simulates 3,000 employees with a Weibull proportional-hazards model (shape 1.15, scale 42 months), so the **true hazard ratios are known**: manager change 1.25 per change, pay +10% vs band 0.78, high overtime 1.80, promoted in last 2 years 0.60, engagement +1 point 0.70, Warehouse 1.40 / Sales 1.20 / IT 0.90 / Finance 0.80 vs Operations. Censoring comes from staggered hire dates (administrative, up to 60 months) plus random exponential censoring. Tenure is rounded up to whole months, so tied event times occur, as in real HR systems.

### Fairness note

`gender` and `age` are generated **only** to audit outcomes. They are **never model features**: `design_matrix()` ignores them (tested), the API rejects them with HTTP 422 (`extra="forbid"`, tested), and the flight-risk list does not contain them. `outputs/fairness_audit.json` reports the high-risk rate by group. In this synthetic data the protected attributes are independent of the hazard, so the differences seen (F 32.9%, M 38.7%, X 55.6% on n = 18) are sampling noise and indirect feature mix, not a modelled effect. With real data the same audit should be reviewed by HR and legal, and proxies (e.g. department mix) should be checked.

## Architecture

```
 scripts/generate_data.py ─┐
                           v
  data.py (synthetic HR, seed 2026) ──> data/quillfield_hr_snapshot.csv
        │
        ├─> km.py  Kaplan-Meier + Greenwood CI, log-rank ──> km_*.csv, logrank_tests.csv, km_curves_by_segment.png
        │
        ├─> train/holdout split (stratified 70/30)
        │      └─> cox.py  Newton-Raphson, Breslow ties ──> cox_summary.csv, hazard_ratio_forest.png
        │             ├─> metrics.py  Harrell's C (train / holdout / oracle)
        │             └─> ph_check.py scaled Schoenfeld test ──> ph_check_schoenfeld.csv
        │
        └─> Cox refit on all data ──> cox_model_full.json
               ├─> risk.py    6/12-month conditional flight risk ──> flight_risk_list.csv
               ├─> planner.py budget planner (ASSUMPTIONS) ──> budget_curve.csv, retention_plan_100k.csv
               ├─> pipeline.fairness_audit ──> fairness_audit.json
               └─> api.py  FastAPI  POST /survival, GET /health, GET /model/hazard-ratios
```

## How to run

```bash
pip install -r requirements.txt
python demo.py                 # end-to-end, about 1 second on CPU; writes data/ and outputs/
python -m pytest -q            # 216 tests
uvicorn serve:app --port 8000  # optional: serve the API (after demo.py)
```

Example request:

```bash
curl -X POST localhost:8000/survival -H 'Content-Type: application/json' -d '{"department":"Warehouse","manager_changes":2,"pay_vs_band":0.9,"overtime":1,"promoted_last_2y":0,"engagement":2.8,"current_tenure_months":6,"horizon_months":24}'
```

The response holds `months_from_now`, `survival` (conditional on being employed at `current_tenure_months`), `p_leave_6m`, `p_leave_12m`, `relative_hazard` and `top_risk_drivers`.

## Measured demo results (real output of `python demo.py`)

```
[Quillfield Logistics (fictional)] 3000 employees, 1497 departures (49.9%), 1503 right-censored (still employed)
Overall median tenure-to-exit: 25 months; S(12)=0.713
Cox converged=True in 4 Newton steps; LR chi2=375.0 (p=3.0e-75)
                   hazard_ratio  hr_lower  hr_upper  true_hr  true_hr_in_ci
manager_changes           1.276     1.199     1.358     1.25           True
pay_vs_band_10pct         0.722     0.672     0.775     0.78          False
overtime                  1.890     1.660     2.151     1.80           True
promoted_last_2y          0.615     0.517     0.732     0.60           True
engagement                0.722     0.668     0.781     0.70           True
dept_Warehouse            1.501     1.281     1.759     1.40           True
dept_Sales                1.139     0.954     1.360     1.20           True
dept_IT                   0.846     0.675     1.061     0.90           True
dept_Finance              0.757     0.606     0.946     0.80           True
Harrell's C: train=0.6708  holdout=0.6583  (oracle with true risk on holdout=0.6573)
PH check (scaled Schoenfeld vs rank(time)): global p=0.792; min per-covariate p=0.109
Active employees scored: 1503; expected departures next 6m=221.8, 12m=397.0; tiers={'medium': 635, 'high': 543, 'low': 325}
Plan @ 100k: {'employees': 250, 'spent': 100000.0, 'departures_avoided': 13.46..., 'replacement_cost_saved': 205312.99..., 'intervention_mix': {'stay_interview_plus_development_plan': 250}}
Done in 1.02 s.
```

Kaplan-Meier by segment (`outputs/km_by_segment.csv`, `outputs/logrank_tests.csv`):

| Segment | Median tenure (months) | S(12 months) |
|---|---|---|
| Finance | 35 | 0.797 |
| IT | 33 | 0.762 |
| Operations | 26 | 0.765 |
| Sales | 24 | 0.695 |
| Warehouse | 18 | 0.614 |
| High overtime: no / yes | 30 / 15 | 0.766 / 0.574 |
| Promoted last 2y: no / yes | 23 / 36 | 0.698 / 0.785 |

Log-rank: department chi2 = 110.8 (df 4, p = 5.0e-23); overtime chi2 = 171.0 (p = 4.4e-39); promotion chi2 = 36.1 (p = 1.8e-9).

Reading the results:

- **Discrimination:** holdout C-index 0.658 equals the C-index of the *true* data-generating risk score (0.657). The model extracts essentially all the signal that exists; the ceiling comes from the randomness of individual exits.
- **Calibration of effects:** 8 of 9 true hazard ratios fall inside the 95% CIs. Pay vs band is estimated slightly stronger (0.72 vs true 0.78). With 9 independent 95% CIs, one miss is expected about 37% of the time.
- **Budget planner** (12-month horizon, retention budget from 0 to 300k USD, `outputs/budget_curve.csv`): 25k avoids 3.7 expected departures, 100k avoids 13.5, 300k avoids 33.3. Under the default **assumptions**, the cheap stay-interview option has the best departures-avoided-per-dollar ratio, so the greedy planner picks it first.

Charts in `outputs/`: `km_curves_by_segment.png`, `hazard_ratio_forest.png`, `individual_survival_curves.png`, `retention_budget_curve.png`.

### Budget planner assumptions (clearly ASSUMPTIONS, not estimates)

| Intervention | Cost / employee | Hazard multiplier | Eligible | Label |
|---|---|---|---|---|
| Stay interview + development plan | 400 | 0.85 | all active | ASSUMPTION |
| Overtime relief rota | 2,500 | 0.70 | high overtime | ASSUMPTION |
| Career path review | 1,200 | 0.80 | not promoted in 2 years | ASSUMPTION |
| Pay to band midpoint | salary gap | exp(beta_pay x gap) from the fitted model | below band | MODEL-IMPLIED, not causal |
| Replacement cost of one departure | 33% of annual salary | | | ASSUMPTION |

Under proportional hazards, multiplying the hazard by m turns survival S into S^m, so the expected departures avoided by an action are S^m - S. All costs and effects are placeholders the client must replace with its own figures or, better, with results from a pilot or A/B test. The "net benefit" column depends entirely on these assumptions.

## What is tested vs not tested

**Tested (216 pytest tests, about 2 s):**
- KM survival and Greenwood SE vs textbook values and statsmodels; CI validity; edge cases (no censoring, all events, median not reached, input validation).
- Log-rank vs the textbook value and statsmodels `survdiff` for 2, 3 and 4 groups.
- Cox coefficients, SEs, log-likelihood and baseline hazard vs statsmodels `PHReg` (with and without ties); Gehan textbook coefficient; finite-difference checks of gradient and Hessian; invariance to row order and translation; scale equivariance; recovery of the true HRs; ridge shrinkage; save/load.
- Harrell's C vs brute force; PH test on PH and non-PH simulated data.
- Flight-risk probabilities, ordering and tiers; planner budget limits, eligibility, PH algebra and monotonicity.
- API: response shape, monotone curve, consistency with the probabilities, rejection of protected attributes and invalid inputs.
- Full pipeline run writes every output file.

**Not tested / limitations:**
- Real HR data: all results are on synthetic data generated from a correctly specified PH model. Real data will be noisier and may violate PH.
- Intervention effects and costs are assumptions; the planner shows consequences of assumptions, not causal effects. The pay-to-band effect is associational.
- Only time-fixed covariates; no time-varying covariates (e.g. an engagement score that changes), no competing risks (voluntary vs involuntary exits), no Efron ties (Breslow only).
- The baseline hazard is held flat beyond the longest observed tenure (60 months), so long-horizon predictions are extrapolations.
- The Schoenfeld test is the classic Grambsch-Therneau approximation, not the newer exact `cox.zph` variant in R.
- The API has no authentication, rate limiting or persistence; `uvicorn serve:app` was not load-tested.
- The fairness audit only reports group rates; no mitigation or proxy analysis is implemented.
