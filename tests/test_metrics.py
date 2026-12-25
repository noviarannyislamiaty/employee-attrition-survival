import numpy as np
import pytest

from attrition_survival.metrics import harrell_c
from conftest import random_survival


def brute_force_c(t, e, r):
    num = den = 0.0
    for i in range(len(t)):
        for j in range(len(t)):
            if e[i] == 1 and t[i] < t[j]:
                den += 1
                num += 1.0 if r[i] > r[j] else 0.5 if r[i] == r[j] else 0.0
    return num / den


@pytest.mark.parametrize("seed", range(6))
def test_matches_brute_force(seed):
    X, t, e = random_survival(seed, n=60)
    r = np.round(X[:, 0], 1)  # introduces risk ties
    assert harrell_c(t, e, r) == pytest.approx(brute_force_c(t, e, r))


def test_perfect_concordance():
    t = np.array([1, 2, 3, 4, 5.0]); e = np.ones(5, dtype=int)
    assert harrell_c(t, e, -t) == 1.0


def test_perfect_discordance():
    t = np.array([1, 2, 3, 4, 5.0]); e = np.ones(5, dtype=int)
    assert harrell_c(t, e, t) == 0.0


def test_constant_scores_half():
    t = np.array([1, 2, 3, 4.0]); e = np.array([1, 0, 1, 1])
    assert harrell_c(t, e, np.zeros(4)) == 0.5


def test_censored_first_not_comparable():
    # subject censored at t=1 cannot anchor a pair
    t = np.array([1, 2.0]); e = np.array([0, 1])
    with pytest.raises(ValueError):
        harrell_c(t, e, [1.0, 0.0])


def test_monotone_transform_invariant():
    X, t, e = random_survival(3, n=80)
    r = X[:, 1]
    assert harrell_c(t, e, r) == pytest.approx(harrell_c(t, e, np.exp(3 * r)))


def test_shape_mismatch():
    with pytest.raises(ValueError):
        harrell_c([1, 2], [1, 1], [0.1])


def test_holdout_c_index_reasonable(hr_df, hr_model):
    from attrition_survival.data import design_matrix
    c = harrell_c(hr_df.tenure_months, hr_df.left_company,
                  hr_model.predict_log_partial_hazard(design_matrix(hr_df).to_numpy()))
    oracle = harrell_c(hr_df.tenure_months, hr_df.left_company, hr_df.true_linear_predictor)
    assert 0.6 < c < 0.8
    assert abs(c - oracle) < 0.03
