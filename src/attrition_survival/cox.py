"""Cox proportional hazards model: Newton-Raphson on the Breslow partial likelihood."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
from scipy import stats


def _risk_set_sums(t_sorted, w, X, need_s2=True):
    """Reverse cumulative sums over risk sets {j: t_j >= t} for each row (sorted asc by t).

    Returns S0, S1, S2 evaluated at the FIRST index of each tied-time block, so every
    subject in a tie block sees the full risk set (Breslow handling of ties).
    """
    S0 = np.cumsum(w[::-1])[::-1]
    wx = w[:, None] * X
    S1 = np.cumsum(wx[::-1], axis=0)[::-1]
    S2 = None
    if need_s2:
        wxx = wx[:, :, None] * X[:, None, :]
        S2 = np.cumsum(wxx[::-1], axis=0)[::-1]
    # map each row to the first row of its tie block
    first = np.searchsorted(t_sorted, t_sorted, side="left")
    S0, S1 = S0[first], S1[first]
    if need_s2:
        S2 = S2[first]
    return S0, S1, S2


def partial_loglik(beta, t, e, X):
    """Breslow log partial likelihood, gradient and Hessian (data assumed sorted by t)."""
    eta = X @ beta
    c = eta.max()
    w = np.exp(eta - c)
    S0, S1, S2 = _risk_set_sums(t, w, X)
    ev = e == 1
    ll = float(np.sum(eta[ev] - (np.log(S0[ev]) + c)))
    mean = S1[ev] / S0[ev, None]
    grad = np.sum(X[ev] - mean, axis=0)
    second = S2[ev] / S0[ev, None, None]
    hess = -np.sum(second - mean[:, :, None] * mean[:, None, :], axis=0)
    return ll, grad, hess


@dataclass
class CoxPH:
    alpha: float = 0.05
    max_iter: int = 50
    tol: float = 1e-9
    penalizer: float = 0.0  # optional ridge (L2) term; 0 = plain maximum partial likelihood
    feature_names: list = field(default_factory=list)

    def fit(self, X, durations, events, feature_names=None):
        X = np.asarray(X, dtype=float)
        t = np.asarray(durations, dtype=float)
        e = np.asarray(events, dtype=int)
        if X.ndim != 2 or X.shape[0] != t.size or t.size != e.size:
            raise ValueError("shape mismatch between X, durations and events")
        if e.sum() == 0:
            raise ValueError("no events: Cox model is not identifiable")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains non-finite values")
        self.feature_names = list(feature_names) if feature_names is not None else [f"x{i}" for i in range(X.shape[1])]
        order = np.argsort(t, kind="mergesort")
        t, e, Xs = t[order], e[order], X[order]
        self.mean_ = Xs.mean(axis=0)
        Xc = Xs - self.mean_
        p = X.shape[1]
        beta = np.zeros(p)
        ll, grad, hess = partial_loglik(beta, t, e, Xc)
        self.loglik_null_ = ll
        ll -= 0.5 * self.penalizer * beta @ beta
        converged = False
        for it in range(1, self.max_iter + 1):
            g = grad - self.penalizer * beta
            H = hess - self.penalizer * np.eye(p)
            step = np.linalg.solve(-H, g)
            # step halving to guarantee ascent
            s = 1.0
            for _ in range(30):
                cand = beta + s * step
                ll_c, grad_c, hess_c = partial_loglik(cand, t, e, Xc)
                ll_c -= 0.5 * self.penalizer * cand @ cand
                if ll_c >= ll - 1e-12:
                    break
                s *= 0.5
            delta = abs(ll_c - ll)
            beta, ll, grad, hess = cand, ll_c, grad_c, hess_c
            if delta < self.tol and np.max(np.abs(s * step)) < 1e-6:
                converged = True
                break
        self.n_iter_, self.converged_ = it, converged
        self.coef_ = beta
        info = -(hess - self.penalizer * np.eye(p))
        self.var_ = np.linalg.inv(info)
        self.se_ = np.sqrt(np.diag(self.var_))
        self.loglik_ = ll
        z = stats.norm.ppf(1 - self.alpha / 2)
        self.z_ = self.coef_ / self.se_
        self.p_values_ = 2 * stats.norm.sf(np.abs(self.z_))
        self.hr_ = np.exp(self.coef_)
        self.hr_lower_ = np.exp(self.coef_ - z * self.se_)
        self.hr_upper_ = np.exp(self.coef_ + z * self.se_)
        self.lr_stat_ = 2 * (self.loglik_ - self.loglik_null_)
        self.lr_p_ = float(stats.chi2.sf(self.lr_stat_, p))
        # Breslow baseline cumulative hazard (at mean covariate)
        w = np.exp(Xc @ beta)
        times = np.unique(t[e == 1])
        S0_all = np.cumsum(w[::-1])[::-1]
        first = np.searchsorted(t, times, side="left")
        d = np.array([((t == s) & (e == 1)).sum() for s in times], dtype=float)
        self.baseline_times_ = times
        self.baseline_cumhaz_ = np.cumsum(d / S0_all[first])
        self._train_sorted = (t, e, Xc)
        return self

    # ------------------------------------------------------------------ prediction
    def _check(self):
        if not hasattr(self, "coef_"):
            raise RuntimeError("model is not fitted")

    def predict_log_partial_hazard(self, X):
        self._check()
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return (X - self.mean_) @ self.coef_

    def predict_partial_hazard(self, X):
        return np.exp(self.predict_log_partial_hazard(X))

    def baseline_cumhaz_at(self, at):
        self._check()
        at = np.atleast_1d(np.asarray(at, dtype=float))
        idx = np.searchsorted(self.baseline_times_, at, side="right") - 1
        return np.where(idx >= 0, self.baseline_cumhaz_[np.clip(idx, 0, None)], 0.0)

    def predict_survival(self, X, times):
        """Matrix (n_subjects, n_times) of S(t | x) = exp(-H0(t) * exp(x b))."""
        ph = self.predict_partial_hazard(X)
        H0 = self.baseline_cumhaz_at(times)
        return np.exp(-np.outer(ph, H0))

    def predict_conditional_leave_prob(self, X, current_tenure, horizon):
        """P(leave within `horizon` months | still employed at `current_tenure`)."""
        ph = self.predict_partial_hazard(X)
        t0 = np.asarray(current_tenure, dtype=float)
        dH = self.baseline_cumhaz_at(t0 + horizon) - self.baseline_cumhaz_at(t0)
        return 1.0 - np.exp(-ph * dH)

    def summary(self):
        import pandas as pd
        self._check()
        return pd.DataFrame({
            "coef": self.coef_, "se": self.se_, "z": self.z_, "p": self.p_values_,
            "hazard_ratio": self.hr_, "hr_lower": self.hr_lower_, "hr_upper": self.hr_upper_,
        }, index=self.feature_names)

    # ------------------------------------------------------------------ persistence
    def to_dict(self):
        self._check()
        return {
            "feature_names": self.feature_names, "mean": self.mean_.tolist(),
            "coef": self.coef_.tolist(), "se": self.se_.tolist(), "alpha": self.alpha,
            "baseline_times": self.baseline_times_.tolist(),
            "baseline_cumhaz": self.baseline_cumhaz_.tolist(),
        }

    @classmethod
    def from_dict(cls, d):
        m = cls(alpha=d.get("alpha", 0.05))
        m.feature_names = list(d["feature_names"])
        m.mean_ = np.array(d["mean"]); m.coef_ = np.array(d["coef"]); m.se_ = np.array(d["se"])
        m.hr_ = np.exp(m.coef_)
        m.baseline_times_ = np.array(d["baseline_times"]); m.baseline_cumhaz_ = np.array(d["baseline_cumhaz"])
        return m

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))
