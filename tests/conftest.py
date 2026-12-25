import numpy as np
import pytest

from attrition_survival.cox import CoxPH
from attrition_survival.data import FEATURES, design_matrix, generate_hr_data

# Gehan (1965) leukaemia remission data, classic textbook example.
GEHAN_6MP_T = [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35]
GEHAN_6MP_E = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
GEHAN_PLACEBO_T = [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23]
GEHAN_PLACEBO_E = [1] * 21


@pytest.fixture(scope="session")
def gehan():
    t = np.array(GEHAN_6MP_T + GEHAN_PLACEBO_T, dtype=float)
    e = np.array(GEHAN_6MP_E + GEHAN_PLACEBO_E)
    g = np.array([0] * 21 + [1] * 21)
    return t, e, g


@pytest.fixture(scope="session")
def hr_df():
    return generate_hr_data(n=1500, seed=11)


@pytest.fixture(scope="session")
def hr_model(hr_df):
    X = design_matrix(hr_df).to_numpy()
    return CoxPH().fit(X, hr_df.tenure_months, hr_df.left_company, FEATURES)


def random_survival(seed, n=150, p=3, ties=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    beta = rng.normal(scale=0.5, size=p)
    t = rng.exponential(10 * np.exp(-X @ beta))
    c = rng.exponential(15, size=n)
    obs = np.minimum(t, c)
    if ties:
        obs = np.ceil(obs)
    e = (t <= c).astype(int)
    return X, obs, e
