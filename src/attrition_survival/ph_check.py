"""Proportional-hazards check via scaled Schoenfeld residuals (Grambsch-Therneau style).

For each covariate the scaled residuals are correlated with a transform of event time
(rank by default, or log, or the KM transform). Under PH the slope is zero; the per-
covariate test statistic T_j = (sum (g_k - gbar) r*_kj)^2 / (d * Var_jj * sum (g_k - gbar)^2)
is approximately chi-square(1). A global test uses the full covariance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .km import KaplanMeier


def schoenfeld_residuals(model):
    t, e, Xc = model._train_sorted
    w = np.exp(Xc @ model.coef_)
    S0 = np.cumsum(w[::-1])[::-1]
    S1 = np.cumsum((w[:, None] * Xc)[::-1], axis=0)[::-1]
    first = np.searchsorted(t, t, side="left")
    ev = e == 1
    resid = Xc[ev] - S1[first][ev] / S0[first][ev, None]
    return t[ev], resid


def schoenfeld_test(model, transform: str = "rank") -> pd.DataFrame:
    times, r = schoenfeld_residuals(model)
    d = r.shape[0]
    V = model.var_
    scaled = d * r @ V + model.coef_
    if transform == "rank":
        g = stats.rankdata(times)
    elif transform == "log":
        g = np.log(times)
    elif transform == "identity":
        g = times.astype(float)
    elif transform == "km":
        t_all, e_all, _ = model._train_sorted
        km = KaplanMeier().fit(t_all, e_all)
        g = 1 - km.predict(times - 1e-9)
    else:
        raise ValueError("transform must be rank, log, identity or km")
    gc = g - g.mean()
    num = gc @ (scaled - model.coef_)  # = d * (gc @ r) @ V
    stat = num ** 2 / (d * np.diag(V) * (gc @ gc))
    p = stats.chi2.sf(stat, 1)
    corr = np.array([np.corrcoef(g, scaled[:, j])[0, 1] for j in range(r.shape[1])])
    U = gc @ r
    glob = float(U @ V @ U * d / (gc @ gc))
    rows = pd.DataFrame({"rho": corr, "chi2": stat, "p": p}, index=model.feature_names)
    rows.loc["GLOBAL"] = [np.nan, glob, stats.chi2.sf(glob, r.shape[1])]
    return rows
