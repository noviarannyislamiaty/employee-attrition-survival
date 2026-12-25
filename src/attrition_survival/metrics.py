"""Harrell's concordance index for right-censored data."""
from __future__ import annotations

import numpy as np


def harrell_c(durations, events, risk_scores) -> float:
    """Harrell's C. A pair (i, j) is comparable when t_i < t_j and subject i had the event.

    Concordant when the higher risk score belongs to the shorter survival time.
    Tied risk scores count 0.5. Higher score = higher risk.
    """
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    r = np.asarray(risk_scores, dtype=float)
    if not (t.shape == e.shape == r.shape) or t.ndim != 1:
        raise ValueError("inputs must be 1-D arrays of equal length")
    num = 0.0
    den = 0.0
    ev_idx = np.nonzero(e == 1)[0]
    for i in ev_idx:  # vectorised over j
        comp = t > t[i]
        n = comp.sum()
        if n == 0:
            continue
        den += n
        num += (r[i] > r[comp]).sum() + 0.5 * (r[i] == r[comp]).sum()
    if den == 0:
        raise ValueError("no comparable pairs")
    return float(num / den)
