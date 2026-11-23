"""TwoBlockRidge (d6c_models.py) against sklearn's Ridge on small random data."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

import d6c_models as m


def data(n=300, ke=40, kp=5, seed=0):
    rng = np.random.default_rng(seed)
    xe = rng.normal(size=(n, ke)) * rng.uniform(0.1, 10, ke)  # columns of very different scales
    xp = rng.normal(size=(n, kp)) * rng.uniform(0.1, 10, kp) + 3
    y = xe[:, 0] * 0.1 + xp[:, 1] * 0.5 + rng.normal(size=n)
    xe[rng.random(xe.shape) < 0.05] = np.nan  # some missing values
    xp[rng.random(xp.shape) < 0.05] = np.nan
    return xe, xp, y


def standardised(xe, xp, xe_new, xp_new):
    """What TwoBlockRidge does before the ridge: training median, mean and std."""
    out = []
    for x, x_new in [(xe, xe_new), (xp, xp_new)]:
        prep = m.Prep(x)
        out.append((prep(x), prep(x_new)))
    return out


@pytest.mark.parametrize("lam_e, lam_p", [(0.1, 0.1), (50.0, 50.0), (1e4, 3.0), (2.0, 800.0)])
def test_both_matches_sklearn(lam_e, lam_p):
    xe, xp, y = data()
    xe_new, xp_new, _ = data(seed=1)
    (ze, ze_new), (zp, zp_new) = standardised(xe, xp, xe_new, xp_new)
    # one penalty per block = one penalty lam_e after multiplying the physiology block by sqrt(lam_e / lam_p)
    c = np.sqrt(lam_e / lam_p)
    ref = Ridge(alpha=lam_e).fit(np.hstack([ze, c * zp]), y).predict(np.hstack([ze_new, c * zp_new]))
    got = m.TwoBlockRidge(xe, xp, y).predict(xe_new, xp_new, "both", lam_e, lam_p)
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("lam", [0.01, 10.0, 1e5])
def test_single_blocks_match_sklearn(lam):
    xe, xp, y = data()
    xe_new, xp_new, _ = data(seed=2)
    (ze, ze_new), (zp, zp_new) = standardised(xe, xp, xe_new, xp_new)
    ridge = m.TwoBlockRidge(xe, xp, y)
    np.testing.assert_allclose(ridge.predict(xe_new, xp_new, "eeg", lam_e=lam),
                               Ridge(alpha=lam).fit(ze, y).predict(ze_new), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(ridge.predict(xe_new, xp_new, "physio", lam_p=lam),
                               Ridge(alpha=lam).fit(zp, y).predict(zp_new), rtol=1e-6, atol=1e-8)


def test_grid_matches_predict():
    """The fast grid gives the same squared errors as predict() for every penalty (pair)."""
    xe, xp, y = data()
    xe_val, xp_val, y_val = data(n=120, seed=3)
    ridge = m.TwoBlockRidge(xe, xp, y)
    grids = ridge.sse_grids(xe_val, xp_val, y_val)
    for i in [0, 9, 20, 36]:
        for j in [0, 14, 36]:
            lam_e, lam_p = m.PENALTIES[i], m.PENALTIES[j]
            sse = np.sum((y_val - ridge.predict(xe_val, xp_val, "both", lam_e, lam_p)) ** 2)
            assert grids["both"][i, j] == pytest.approx(sse, rel=1e-8)
        sse_e = np.sum((y_val - ridge.predict(xe_val, xp_val, "eeg", lam_e=m.PENALTIES[i])) ** 2)
        sse_p = np.sum((y_val - ridge.predict(xe_val, xp_val, "physio", lam_p=m.PENALTIES[i])) ** 2)
        assert grids["eeg"][i] == pytest.approx(sse_e, rel=1e-8)
        assert grids["physio"][i] == pytest.approx(sse_p, rel=1e-8)


def test_more_columns_than_rows():
    """1953 EEG numbers can exceed the rows of a small inner fold: the ridge must stay finite."""
    xe, xp, y = data(n=60, ke=200)
    xe_new, xp_new, _ = data(n=10, ke=200, seed=4)
    (ze, ze_new), (zp, zp_new) = standardised(xe, xp, xe_new, xp_new)
    got = m.TwoBlockRidge(xe, xp, y).predict(xe_new, xp_new, "both", 5.0, 5.0)
    ref = Ridge(alpha=5.0).fit(np.hstack([ze, zp]), y).predict(np.hstack([ze_new, zp_new]))
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-8)


def test_training_values_only():
    """Median, mean and std come from the training rows: changing the test rows changes nothing in them."""
    xe, xp, y = data()
    ridge = m.TwoBlockRidge(xe, xp, y)
    xe_new, xp_new, _ = data(seed=5)
    a = ridge.predict(xe_new[:5], xp_new[:5], "both", 1.0, 1.0)
    b = ridge.predict(np.vstack([xe_new[:5], xe_new[5:] * 100]), np.vstack([xp_new[:5], xp_new[5:] * 100]),
                      "both", 1.0, 1.0)[:5]
    np.testing.assert_allclose(a, b)
