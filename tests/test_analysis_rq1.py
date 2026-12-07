"""ANALYSIS_PLAN Phase 3: statistics used by the RQ1 tables, on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from p116a import rq1


def test_window_diff_per_event():
    m = pd.DataFrame([[1.0, 1.0, -1.0, -3.0], [0.0, 2.0, 0.0, np.nan]], columns=[-40, -35, -5, -2])
    d = rq1.window_diff(m, (-10, -1), (-60, -31))
    assert d.iloc[0] == pytest.approx(-2.0 - 1.0)
    assert d.iloc[1] == pytest.approx(0.0 - 1.0)


def test_boot_mean_ci_contains_mean_and_is_reproducible():
    v = np.arange(34, dtype=float)
    a = rq1.boot_mean_ci(v, n=500, seed=1)
    b = rq1.boot_mean_ci(v, n=500, seed=1)
    assert a == b
    mean, lo, hi = a
    assert lo < mean < hi and mean == pytest.approx(16.5)


def test_halflife_linear_recovery():
    idx = np.arange(-20, 31)
    c = pd.Series(0.0, index=idx)
    c.loc[-5:0] = -1.0
    c.loc[1:10] = -1.0 + np.arange(1, 11) / 10  # back to 0 at +10
    assert rq1.halflife(c, trough_win=(-10, 5)) == 5


def test_halflife_nan_without_drop():
    c = pd.Series(0.2, index=np.arange(-20, 31))
    assert np.isnan(rq1.halflife(c, trough_win=(-10, 5)))


def test_band_recovery_needs_consecutive_minutes():
    idx = np.arange(0, 10)
    lo = pd.Series([-3, -3, -0.5, -2, -0.4, -0.3, -0.2, -0.1, -0.1, -0.1], index=idx)
    hi = pd.Series([-1, -1, 0.5, -1, 0.4, 0.3, 0.2, 0.1, 0.1, 0.1], index=idx)
    assert rq1.band_recovery(lo, hi, start=0, run=3) == 4


def test_kyle_lambda_per_minute():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = 2.0 * x + 0.5 + 0.01 * rng.normal(size=(200, 3))
    y[0, 0] = np.nan
    lam = rq1.kyle_lambda(y, x)
    assert lam == pytest.approx([2.0, 2.0, 2.0], abs=0.01)


def test_kyle_lambda_bootstrap_resamples_events_with_their_controls():
    # events x controls x minutes: lambda 1 everywhere; band must be tight around 1
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 5, 4))
    y = x + 0.001 * rng.normal(size=(30, 5, 4))
    lo, hi = rq1.kyle_lambda_band(y, x, n=200, seed=0)
    assert np.all(lo > 0.99) and np.all(hi < 1.01)
