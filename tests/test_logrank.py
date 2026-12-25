import numpy as np
import pytest
from statsmodels.duration.survfunc import survdiff

from attrition_survival.km import logrank_test
from conftest import random_survival


def test_gehan_textbook(gehan):
    t, e, g = gehan
    r = logrank_test(t, e, g)
    assert r.statistic == pytest.approx(16.79, abs=0.01)  # textbook value
    assert r.df == 1
    assert r.p_value < 1e-4


def test_gehan_observed_expected(gehan):
    t, e, g = gehan
    r = logrank_test(t, e, g)
    assert r.observed.tolist() == [9, 21]
    assert r.expected.sum() == pytest.approx(30)


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("seed", range(4))
def test_matches_statsmodels(k, seed):
    _, t, e = random_survival(seed, n=200)
    g = np.random.default_rng(seed + 100).integers(0, k, size=t.size)
    r = logrank_test(t, e, g)
    stat, p = survdiff(t, e, g)
    assert r.statistic == pytest.approx(stat, rel=1e-8)
    assert r.p_value == pytest.approx(p, rel=1e-6)


def test_label_permutation_invariant(gehan):
    t, e, g = gehan
    a = logrank_test(t, e, g).statistic
    b = logrank_test(t, e, np.where(g == 0, "z", "a")).statistic
    assert a == pytest.approx(b)


def test_identical_groups_zero_statistic():
    t = np.array([1, 2, 3, 4, 1, 2, 3, 4.0])
    e = np.array([1, 1, 0, 1, 1, 1, 0, 1])
    g = np.array([0] * 4 + [1] * 4)
    assert logrank_test(t, e, g).statistic == pytest.approx(0.0, abs=1e-12)


def test_single_group_raises():
    with pytest.raises(ValueError):
        logrank_test([1, 2], [1, 1], [0, 0])


def test_group_shape_mismatch():
    with pytest.raises(ValueError):
        logrank_test([1, 2], [1, 1], [0])
