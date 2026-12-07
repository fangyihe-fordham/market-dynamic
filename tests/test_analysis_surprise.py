"""ANALYSIS_PLAN Phase 2: surprise construction on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from p116a import surprise as su


def test_rate_change_bp_is_minus_price_change():
    mid = pd.Series({-11: 95.50, 19: 95.40})
    assert su.rate_change_bp(mid, -11, 19) == pytest.approx(10.0)


def test_mp1_scales_by_days_left_in_month():
    # 2025-09-17: D = 30, d = 17, D - d = 13
    assert su.mp1_value("2025-09-17", dz0=10.0, dz1=99.0, threshold=7) == pytest.approx(10.0 * 30 / 13)


def test_mp1_uses_next_month_unscaled_near_month_end():
    # 2025-07-30: D = 31, d = 30, D - d = 1 < 7 -> ZQ1 change, unscaled
    assert su.mp1_value("2025-07-30", dz0=10.0, dz1=4.0, threshold=7) == pytest.approx(4.0)


def test_mp1_kuttner_three_day_threshold():
    # 2024-01-31? D - d = 0 -> ZQ1; 2023-07-26: D = 31, d = 26, D - d = 5 >= 3 -> scaled ZQ0
    assert su.mp1_value("2023-07-26", dz0=5.0, dz1=1.0, threshold=3) == pytest.approx(5.0 * 31 / 5)
    assert su.mp1_value("2023-07-26", dz0=5.0, dz1=1.0, threshold=7) == pytest.approx(1.0)


def test_decision_from_target_upper_bound():
    fred = pd.DataFrame({"date": ["2025-09-16", "2025-09-17", "2025-09-18", "2025-09-19"],
                         "upper": [4.50, 4.50, 4.25, 4.25]})
    assert su.decision_bp(fred, "2025-09-17") == pytest.approx(-25.0)
    fred2 = pd.DataFrame({"date": ["2025-07-29", "2025-07-31"], "upper": [4.50, 4.50]})
    assert su.decision_bp(fred2, "2025-07-30") == pytest.approx(0.0)


def test_post_return_ticks_bp_and_ffill_guard():
    df = pd.DataFrame({"min_rel": [-1, 9, 29], "mid_eom": [100.0, 100.5, 99.0], "ffilled": [0, 0, 1]})
    r = su.post_returns(df, tick=0.25, horizons={"10": 9, "30": 29})
    assert r["ret_10_ticks"] == pytest.approx(2.0)
    assert r["ret_10_bp"] == pytest.approx(np.log(100.5 / 100.0) * 1e4)
    assert np.isnan(r["ret_30_ticks"]) and np.isnan(r["ret_30_bp"])  # endpoint was forward-filled


def test_pc1_sign_follows_mp1_and_unit_variance():
    rng = np.random.default_rng(0)
    f = rng.normal(size=40)
    x = pd.DataFrame({"mp1": f + 0.1 * rng.normal(size=40), "a": 2 * f, "b": f + 0.2 * rng.normal(size=40)})
    pc, load = su.first_pc(x)
    assert np.corrcoef(pc, x.mp1)[0, 1] > 0.9
    assert np.std(pc, ddof=1) == pytest.approx(1.0)
    assert (load > 0).all()


# ---- Gate B item 4: pc1_post (no overlap with the OFI window) -------------------------------------
def test_post_window_starts_at_minute_minus_one():
    assert su.WINDOWS["_post"] == (-1, 19)
    assert su.WINDOWS[""] == (-11, 19)


def test_first_pc_aligns_with_given_series():
    rng = np.random.default_rng(1)
    f = rng.normal(size=30)
    x = pd.DataFrame({"a": -f, "b": -f + 0.1 * rng.normal(size=30)})
    pc, _ = su.first_pc(x, align=pd.Series(f))
    assert np.corrcoef(pc, f)[0, 1] > 0.9


def test_overlap_share_of_pre_window_move():
    rng = np.random.default_rng(2)
    pre, post = rng.normal(scale=1.0, size=5000), rng.normal(scale=2.0, size=5000)
    full = pre + post
    out = su.overlap_share(pc=full, full=full, pre=pre)
    assert out["cov_share_pre"] == pytest.approx(0.2, abs=0.03)   # var(pre) / var(full) = 1 / 5
    assert out["r2_pc_on_pre"] == pytest.approx(0.2, abs=0.03)
