"""ANALYSIS_PLAN Phase 4: statistics used by the RQ2 tables, on synthetic data."""
import math

import numpy as np
import pandas as pd
import pytest

from p116a import rq2


def test_window_trade_ofi_sums_before_normalising():
    m = pd.DataFrame({"min_rel": [-21, -20, -1, 0], "vol_buy": [99, 10, 30, 99], "vol_sell": [0, 20, 0, 0]})
    # window [-20, -1]: (10 + 30 - 20) / (10 + 30 + 20)
    assert rq2.trade_ofi(m, (-20, -1)) == pytest.approx(20 / 60)


def test_lofi_count_net_bid_build_over_all_adds_and_cancels():
    m = pd.DataFrame({"min_rel": [-2, -1], "n_add_bid": [10, 6], "n_cancel_bid": [2, 1], "n_add_ask": [5, 5],
                      "n_cancel_ask": [4, 1], "n_add": [15, 11], "n_cancel": [6, 2]})
    # ((10-2)-(5-4)) + ((6-1)-(5-1)) = 7 + 1 = 8; denominator 15 + 6 + 11 + 2 = 34
    assert rq2.lofi_count(m, (-2, -1)) == pytest.approx(8 / 34)


def test_ofi_nan_without_activity():
    m = pd.DataFrame({"min_rel": [-1], "vol_buy": [0], "vol_sell": [0]})
    assert np.isnan(rq2.trade_ofi(m, (-1, -1)))


def test_ols_hc1_matches_hand_formula():
    rng = np.random.default_rng(0)
    x = rng.normal(size=50)
    y = 1.0 - 2.0 * x + rng.normal(size=50) * (1 + np.abs(x))
    r = rq2.ols_hc1(y, x)
    X = np.column_stack([np.ones(50), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    xtx = np.linalg.inv(X.T @ X)
    v = xtx @ (X.T * e ** 2) @ X @ xtx * 50 / 48
    assert r["beta"] == pytest.approx(b[1])
    assert r["se"] == pytest.approx(math.sqrt(v[1, 1]))
    assert r["n"] == 50


def test_ols_hc1_drops_missing_pairs():
    r = rq2.ols_hc1(np.array([1.0, 2.0, np.nan, 4.0, 5.0]), np.array([1.0, 2.0, 3.0, np.nan, 5.0]))
    assert r["n"] == 3 and r["beta"] == pytest.approx(1.0)


def test_permutation_p_small_for_strong_and_large_for_null():
    rng = np.random.default_rng(1)
    x = rng.normal(size=34)
    assert rq2.perm_p(2 * x + 0.1 * rng.normal(size=34), x, n=2000, seed=0) < 0.01
    assert rq2.perm_p(rng.normal(size=34), x, n=2000, seed=0) > 0.05


def test_fisher_exact_two_sided_known_value():
    # classic tea-tasting table [[3, 1], [1, 3]]: two-sided p = 0.4857
    assert rq2.fisher_exact([[3, 1], [1, 3]]) == pytest.approx(34 / 70, abs=1e-4)
    assert rq2.fisher_exact([[8, 0], [0, 8]]) == pytest.approx(2 / 12870, rel=1e-6)


def test_sign_table_drops_zeros():
    t = rq2.sign_table(np.array([1.0, -1, 2, -3, 0, 1]), np.array([1.0, -1, -2, -3, 5, 0]))
    # rows x>0 / x<0, cols y>0 / y<0; pairs with a zero are dropped
    assert t.tolist() == [[1, 1], [0, 2]]


def test_cluster_ols_se_equals_hc1_with_singleton_clusters():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 2))
    y = x @ [0.5, -1.0] + rng.normal(size=40)
    a = rq2.ols_cluster(y, x, groups=np.arange(40))
    # CR1 with G = n: factor G/(G-1) * (n-1)/(n-k) vs HC1 n/(n-k)
    X = np.column_stack([np.ones(40), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    xtx = np.linalg.inv(X.T @ X)
    v = xtx @ (X.T * e ** 2) @ X @ xtx * (40 / 39) * (39 / 37)
    assert a["beta"] == pytest.approx(b[1:])
    assert a["se"] == pytest.approx(np.sqrt(np.diag(v))[1:])


def test_power_and_minimum_detectable_correlation():
    rho = rq2.min_detectable_rho(n=34, alpha=0.05, power=0.8)
    assert rq2.power_rho(rho, n=34, alpha=0.05) == pytest.approx(0.8, abs=1e-6)
    assert 0.45 < rho < 0.48  # Fisher-z approximation for n = 34


def test_t_two_sided_p():
    assert rq2.t_p(2.0, df=30) == pytest.approx(0.0546, abs=5e-4)
    assert rq2.t_p(0.0, df=10) == pytest.approx(1.0)


def test_bht_effect_to_correlation():
    # surprise events only: r = mu / sqrt(mu^2 + sd^2)
    assert rq2.bht_r(mu=3.0, sd1=4.0) == pytest.approx(0.6)
    # diluted over all events (share p carry the signal, others mean 0 with sd0)
    p, mu, s1, s0 = 0.25, 3.0, 4.0, 4.0
    want = np.sqrt(p) * mu / np.sqrt((1 - p) * s0 ** 2 + p * s1 ** 2 + p * mu ** 2)
    assert rq2.bht_r(mu=mu, sd1=s1, sd0=s0, p=p) == pytest.approx(want)
