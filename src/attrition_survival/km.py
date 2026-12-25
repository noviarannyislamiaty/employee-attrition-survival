"""Kaplan-Meier estimator with Greenwood variance, and the k-sample log-rank test."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def _validate(durations, events):
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    if t.ndim != 1 or t.shape != e.shape:
        raise ValueError("durations and events must be 1-D arrays of equal length")
    if t.size == 0:
        raise ValueError("empty input")
    if np.any(t < 0) or not np.all(np.isfinite(t)):
        raise ValueError("durations must be finite and non-negative")
    if not np.all(np.isin(e, (0, 1))):
        raise ValueError("events must be 0/1")
    return t, e


@dataclass
class KaplanMeier:
    """Product-limit estimator. CIs use Greenwood's formula.

    ci_method: "log-log" (default; stays within [0, 1]) or "plain".
    """
    alpha: float = 0.05
    ci_method: str = "log-log"

    def fit(self, durations, events):
        t, e = _validate(durations, events)
        if self.ci_method not in ("log-log", "plain"):
            raise ValueError("ci_method must be 'log-log' or 'plain'")
        times = np.unique(t[e == 1])
        n_risk = np.array([(t >= s).sum() for s in times], dtype=float)
        d = np.array([((t == s) & (e == 1)).sum() for s in times], dtype=float)
        surv = np.cumprod(1.0 - d / n_risk)
        with np.errstate(divide="ignore", invalid="ignore"):
            gw_terms = np.where(n_risk > d, d / (n_risk * (n_risk - d)), np.inf)
        gw = np.cumsum(gw_terms)
        with np.errstate(invalid="ignore"):
            se = surv * np.sqrt(gw)
        se = np.where(surv == 0, 0.0, se)
        z = stats.norm.ppf(1 - self.alpha / 2)
        if self.ci_method == "plain":
            lo, hi = np.clip(surv - z * se, 0, 1), np.clip(surv + z * se, 0, 1)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                log_s = np.log(surv)
                sd = np.sqrt(gw) / np.abs(log_s)
                lo = surv ** np.exp(z * sd)
                hi = surv ** np.exp(-z * sd)
            bad = ~np.isfinite(sd) | (surv >= 1) | (surv <= 0)
            lo = np.where(bad, surv, lo)
            hi = np.where(bad, surv, hi)
        self.timeline_, self.n_at_risk_, self.n_events_ = times, n_risk, d
        self.survival_, self.se_, self.ci_lower_, self.ci_upper_ = surv, se, lo, hi
        self.n_, self.n_events_total_ = t.size, int(e.sum())
        return self

    def predict(self, at):
        """Right-continuous step function S(t)."""
        at = np.atleast_1d(np.asarray(at, dtype=float))
        idx = np.searchsorted(self.timeline_, at, side="right") - 1
        out = np.where(idx >= 0, self.survival_[np.clip(idx, 0, None)], 1.0)
        return out

    def median_survival(self):
        below = np.nonzero(self.survival_ <= 0.5)[0]
        return float(self.timeline_[below[0]]) if below.size else float("inf")

    def table(self):
        import pandas as pd
        return pd.DataFrame({
            "time": self.timeline_, "n_at_risk": self.n_at_risk_, "n_events": self.n_events_,
            "survival": self.survival_, "se": self.se_,
            "ci_lower": self.ci_lower_, "ci_upper": self.ci_upper_,
        })


@dataclass
class LogRankResult:
    statistic: float
    df: int
    p_value: float
    observed: np.ndarray
    expected: np.ndarray
    groups: list


def logrank_test(durations, events, groups) -> LogRankResult:
    """k-sample log-rank (Mantel-Haenszel) test with full covariance matrix."""
    t, e = _validate(durations, events)
    g = np.asarray(groups)
    if g.shape != t.shape:
        raise ValueError("groups must match durations")
    labels = sorted(np.unique(g).tolist(), key=str)
    k = len(labels)
    if k < 2:
        raise ValueError("need at least two groups")
    index = {lab: i for i, lab in enumerate(labels)}
    gi = np.array([index[x] for x in g.tolist()])
    times = np.unique(t[e == 1])
    O = np.zeros(k); E = np.zeros(k); V = np.zeros((k, k))
    for s in times:
        at_risk = t >= s
        n_j = np.bincount(gi[at_risk], minlength=k).astype(float)
        d_j = np.bincount(gi[(t == s) & (e == 1)], minlength=k).astype(float)
        n, d = n_j.sum(), d_j.sum()
        O += d_j
        E += d * n_j / n
        if n > 1:
            f = d * (n - d) / (n * n * (n - 1))
            V += f * (np.diag(n_j * n) - np.outer(n_j, n_j))
    diff = (O - E)[:-1]
    Vr = V[:-1, :-1]
    stat = float(diff @ np.linalg.solve(Vr, diff))
    p = float(stats.chi2.sf(stat, k - 1))
    return LogRankResult(stat, k - 1, p, O, E, labels)
