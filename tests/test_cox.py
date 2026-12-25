import numpy as np
import pytest
from statsmodels.duration.hazard_regression import PHReg

from attrition_survival.cox import CoxPH, partial_loglik
from attrition_survival.data import FEATURES, TRUE_HAZARD_RATIOS
from conftest import random_survival


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("ties", [True, False])
def test_matches_statsmodels_phreg(seed, ties):
    X, t, e = random_survival(seed, ties=ties)
    m = CoxPH().fit(X, t, e)
    r = PHReg(t, X, e, ties="breslow").fit()
    np.testing.assert_allclose(m.coef_, r.params, atol=1e-7)
    np.testing.assert_allclose(m.se_, r.bse, atol=1e-7)


@pytest.mark.parametrize("seed", range(3))
def test_loglik_matches_statsmodels(seed):
    X, t, e = random_survival(seed)
    m = CoxPH().fit(X, t, e)
    mod = PHReg(t, X, e, ties="breslow")
    assert m.loglik_ == pytest.approx(mod.loglike(m.coef_), rel=1e-10)


@pytest.mark.parametrize("seed", range(3))
def test_baseline_cumhaz_matches_statsmodels(seed):
    X, t, e = random_survival(seed)
    m = CoxPH().fit(X, t, e)
    r = PHReg(t, X, e, ties="breslow").fit()
    bt, bh, _ = r.baseline_cumulative_hazard[0]
    mine = m.baseline_cumhaz_ * np.exp(-m.mean_ @ m.coef_)  # rescale to x = 0
    # statsmodels reports the value just before each event time (shifted by one)
    np.testing.assert_allclose(mine[:-1], bh[1:len(mine)], rtol=1e-8)


def test_gehan_textbook_breslow(gehan):
    t, e, g = gehan
    m = CoxPH().fit(g[:, None], t, e)
    assert m.coef_[0] == pytest.approx(1.509, abs=1e-3)   # Breslow ties, textbook
    assert m.se_[0] == pytest.approx(0.410, abs=1e-3)
    assert m.hr_[0] == pytest.approx(4.52, abs=0.01)


def test_hr_recovery_on_synthetic(hr_model):
    s = hr_model.summary()
    covered = sum(s.loc[f, "hr_lower"] <= TRUE_HAZARD_RATIOS[f] <= s.loc[f, "hr_upper"] for f in FEATURES)
    assert covered >= 7  # 95% CIs: expect ~8.5 of 9


@pytest.mark.parametrize("feature", FEATURES)
def test_hr_direction_correct(hr_model, feature):
    true = TRUE_HAZARD_RATIOS[feature]
    est = hr_model.summary().loc[feature, "hazard_ratio"]
    assert abs(np.log(est) - np.log(true)) < 0.35


def test_converged(hr_model):
    assert hr_model.converged_ and hr_model.n_iter_ < 20


def test_gradient_zero_at_optimum():
    X, t, e = random_survival(1)
    m = CoxPH().fit(X, t, e)
    ts, es, Xc = m._train_sorted
    _, g, _ = partial_loglik(m.coef_, ts, es, Xc)
    assert np.max(np.abs(g)) < 1e-6


@pytest.mark.parametrize("seed", range(3))
def test_gradient_and_hessian_finite_difference(seed):
    X, t, e = random_survival(seed, p=2)
    o = np.argsort(t, kind="mergesort")
    t, e, X = t[o], e[o], X[o]
    b = np.array([0.3, -0.2])
    ll, g, H = partial_loglik(b, t, e, X)
    h = 1e-5
    for j in range(2):
        d = np.zeros(2); d[j] = h
        lp, gp, _ = partial_loglik(b + d, t, e, X)
        lm, gm, _ = partial_loglik(b - d, t, e, X)
        assert (lp - lm) / (2 * h) == pytest.approx(g[j], rel=1e-5)
        np.testing.assert_allclose((gp - gm) / (2 * h), H[:, j], rtol=1e-4, atol=1e-6)


def test_row_order_invariance():
    X, t, e = random_survival(4)
    p = np.random.default_rng(0).permutation(len(t))
    a = CoxPH().fit(X, t, e).coef_
    b = CoxPH().fit(X[p], t[p], e[p]).coef_
    np.testing.assert_allclose(a, b, atol=1e-10)


def test_translation_invariance():
    X, t, e = random_survival(5)
    np.testing.assert_allclose(CoxPH().fit(X, t, e).coef_, CoxPH().fit(X + 7.5, t, e).coef_, atol=1e-9)


def test_scale_equivariance():
    X, t, e = random_survival(6)
    a = CoxPH().fit(X, t, e).coef_
    b = CoxPH().fit(X * 2.0, t, e).coef_
    np.testing.assert_allclose(a, 2 * b, atol=1e-8)


def test_survival_predictions_valid(hr_model, hr_df):
    from attrition_survival.data import design_matrix
    X = design_matrix(hr_df.head(50)).to_numpy()
    S = hr_model.predict_survival(X, np.arange(0, 61))
    assert S.shape == (50, 61)
    assert np.all((S >= 0) & (S <= 1))
    assert np.all(np.diff(S, axis=1) <= 1e-15)
    assert np.allclose(S[:, 0], 1.0)


def test_higher_partial_hazard_lower_survival(hr_model, hr_df):
    from attrition_survival.data import design_matrix
    X = design_matrix(hr_df.head(200)).to_numpy()
    ph = hr_model.predict_partial_hazard(X)
    S = hr_model.predict_survival(X, [24])[:, 0]
    assert np.corrcoef(ph, S)[0, 1] < -0.9
    i, j = np.argmax(ph), np.argmin(ph)
    assert S[i] < S[j]


def test_conditional_prob_consistent(hr_model, hr_df):
    from attrition_survival.data import design_matrix
    X = design_matrix(hr_df.head(30)).to_numpy()
    t0 = np.full(30, 10.0)
    p = hr_model.predict_conditional_leave_prob(X, t0, 12)
    S10 = hr_model.predict_survival(X, [10])[:, 0]
    S22 = hr_model.predict_survival(X, [22])[:, 0]
    np.testing.assert_allclose(p, 1 - S22 / S10, rtol=1e-10)


def test_save_load_roundtrip(hr_model, hr_df, tmp_path):
    from attrition_survival.data import design_matrix
    path = tmp_path / "m.json"
    hr_model.save(path)
    m2 = CoxPH.load(path)
    X = design_matrix(hr_df.head(20)).to_numpy()
    np.testing.assert_allclose(m2.predict_survival(X, [6, 12, 24]), hr_model.predict_survival(X, [6, 12, 24]))
    assert m2.feature_names == hr_model.feature_names


@pytest.mark.parametrize("pen", [0.5, 5.0, 50.0])
def test_penalizer_shrinks(pen):
    X, t, e = random_survival(7)
    a = np.linalg.norm(CoxPH().fit(X, t, e).coef_)
    b = np.linalg.norm(CoxPH(penalizer=pen).fit(X, t, e).coef_)
    assert b < a


def test_hr_ci_contains_point(hr_model):
    assert np.all(hr_model.hr_lower_ < hr_model.hr_) and np.all(hr_model.hr_ < hr_model.hr_upper_)


def test_lr_test_significant(hr_model):
    assert hr_model.lr_stat_ > 50 and hr_model.lr_p_ < 1e-10


def test_unfitted_raises():
    with pytest.raises(RuntimeError):
        CoxPH().predict_partial_hazard([[1.0]])


@pytest.mark.parametrize("X,t,e", [
    (np.ones((3, 1)), [1, 2], [1, 1]),
    (np.array([[1.0], [2.0]]), [1, 2], [0, 0]),
    (np.array([[1.0], [np.inf]]), [1, 2], [1, 1]),
    (np.ones(3), [1, 2, 3], [1, 1, 1]),
])
def test_fit_validation(X, t, e):
    with pytest.raises(ValueError):
        CoxPH().fit(X, t, e)
