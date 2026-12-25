import numpy as np
import pytest
from statsmodels.duration.survfunc import SurvfuncRight

from attrition_survival.km import KaplanMeier
from conftest import GEHAN_6MP_E, GEHAN_6MP_T, random_survival

# Textbook values (Kleinbaum & Klein; Collett) for the 6-MP arm of Gehan's data.
TEXTBOOK = [(6, 0.857, 0.076), (7, 0.807, 0.087), (10, 0.753, 0.096), (13, 0.690, 0.107),
            (16, 0.627, 0.114), (22, 0.538, 0.128), (23, 0.448, 0.135)]


@pytest.fixture(scope="module")
def km6():
    return KaplanMeier().fit(GEHAN_6MP_T, GEHAN_6MP_E)


@pytest.mark.parametrize("time,surv,se", TEXTBOOK)
def test_textbook_survival(km6, time, surv, se):
    assert km6.predict(time)[0] == pytest.approx(surv, abs=5e-4)


@pytest.mark.parametrize("time,surv,se", TEXTBOOK)
def test_textbook_greenwood_se(km6, time, surv, se):
    i = list(km6.timeline_).index(time)
    assert km6.se_[i] == pytest.approx(se, abs=5e-4)


def test_textbook_median(km6):
    assert km6.median_survival() == 23


@pytest.mark.parametrize("seed", range(6))
def test_matches_statsmodels(seed):
    _, t, e = random_survival(seed)
    km = KaplanMeier().fit(t, e)
    sf = SurvfuncRight(t, e)
    np.testing.assert_allclose(km.timeline_, sf.surv_times)
    np.testing.assert_allclose(km.survival_, sf.surv_prob, atol=1e-12)
    pos = km.survival_ > 0
    np.testing.assert_allclose(km.se_[pos], sf.surv_prob_se[pos], atol=1e-10)
    assert np.all(km.se_[~pos] == 0)  # statsmodels returns NaN when S(t)=0; we report 0


@pytest.mark.parametrize("method", ["log-log", "plain"])
@pytest.mark.parametrize("seed", range(3))
def test_ci_bounds_valid(method, seed):
    _, t, e = random_survival(seed)
    km = KaplanMeier(ci_method=method).fit(t, e)
    assert np.all(km.ci_lower_ >= 0) and np.all(km.ci_upper_ <= 1)
    assert np.all(km.ci_lower_ <= km.survival_ + 1e-12)
    assert np.all(km.ci_upper_ >= km.survival_ - 1e-12)


def test_survival_monotone(km6):
    assert np.all(np.diff(km6.survival_) <= 0)


def test_predict_before_first_event_is_one(km6):
    assert km6.predict([0, 5.99]).tolist() == [1.0, 1.0]


def test_no_censoring_equals_empirical():
    t = np.array([1, 2, 2, 3, 5, 8.0])
    km = KaplanMeier().fit(t, np.ones(6, dtype=int))
    for s in [1, 2, 3, 5, 8]:
        assert km.predict(s)[0] == pytest.approx((t > s).mean())


def test_all_events_reach_zero():
    km = KaplanMeier().fit([1, 2, 3], [1, 1, 1])
    assert km.survival_[-1] == 0.0
    assert km.median_survival() == 2


def test_median_not_reached():
    km = KaplanMeier().fit([1, 2, 3, 4], [1, 0, 0, 0])
    assert km.median_survival() == float("inf")


def test_wider_alpha_gives_narrower_ci(km6):
    k90 = KaplanMeier(alpha=0.10).fit(GEHAN_6MP_T, GEHAN_6MP_E)
    assert np.all((k90.ci_upper_ - k90.ci_lower_) <= (km6.ci_upper_ - km6.ci_lower_) + 1e-12)


def test_table_columns(km6):
    assert list(km6.table().columns) == ["time", "n_at_risk", "n_events", "survival", "se", "ci_lower", "ci_upper"]


@pytest.mark.parametrize("t,e", [
    ([1, 2], [1]),
    ([], []),
    ([-1, 2], [1, 1]),
    ([1, np.nan], [1, 1]),
    ([1, 2], [1, 2]),
])
def test_validation_errors(t, e):
    with pytest.raises(ValueError):
        KaplanMeier().fit(t, e)


def test_bad_ci_method():
    with pytest.raises(ValueError):
        KaplanMeier(ci_method="arcsine").fit([1, 2], [1, 1])
