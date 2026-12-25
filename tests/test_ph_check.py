import numpy as np
import pytest

from attrition_survival.cox import CoxPH
from attrition_survival.ph_check import schoenfeld_residuals, schoenfeld_test


def nonph_data(seed=0, n=1500):
    """x has HR 4 before t=5 and HR 0.25 afterwards (crossing hazards)."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n).astype(float)
    z = rng.normal(size=n)
    lam = 0.08 * np.exp(0.3 * z)
    h1 = lam * np.where(x == 1, 4.0, 1.0)
    h2 = lam * np.where(x == 1, 0.25, 1.0)
    E = rng.exponential(size=n)
    t = np.where(E < h1 * 5, E / h1, 5 + (E - h1 * 5) / h2)
    c = rng.uniform(1, 40, n)
    return np.column_stack([x, z]), np.minimum(t, c), (t <= c).astype(int)


@pytest.mark.parametrize("transform", ["rank", "log", "identity", "km"])
def test_ph_holds_on_ph_data(hr_model, transform):
    res = schoenfeld_test(hr_model, transform)
    assert res.loc["GLOBAL", "p"] > 0.01


@pytest.mark.parametrize("transform", ["rank", "log", "km"])
def test_detects_nonproportional(transform):
    X, t, e = nonph_data()
    m = CoxPH().fit(X, t, e, ["x", "z"])
    res = schoenfeld_test(m, transform)
    assert res.loc["x", "p"] < 1e-3
    assert res.loc["x", "rho"] < 0  # effect decreases over time
    assert res.loc["z", "p"] > 0.001


def test_residuals_sum_to_zero_at_mle(hr_model):
    _, r = schoenfeld_residuals(hr_model)
    assert np.max(np.abs(r.sum(axis=0))) < 1e-6  # score equations


def test_output_shape(hr_model):
    res = schoenfeld_test(hr_model)
    assert list(res.columns) == ["rho", "chi2", "p"]
    assert len(res) == len(hr_model.feature_names) + 1


def test_bad_transform(hr_model):
    with pytest.raises(ValueError):
        schoenfeld_test(hr_model, "sqrt")
