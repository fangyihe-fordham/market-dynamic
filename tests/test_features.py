"""Unit tests on synthetic data (SKILL.md「测试」). Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from p116 import constants as C
from p116.common import NS_PER_MIN, NS_PER_S, bucket, et_to_utc_ns
from p116.features.book import mbp_minute, mbp_second, reduce_mbp
from p116.features.mbo import MBOAccumulator
from p116.features.status import nontrading_intervals, velocity_logic
from p116.features.trades import trades_minute

S = NS_PER_S
MS = 1_000_000


# ------------------------------------------------------------------ DST / t0
@pytest.mark.parametrize("d,utc_hour", [
    ("2019-03-20", 18),  # after DST start (2019-03-10): EDT
    ("2020-11-05", 19),  # after DST end (2020-11-01): EST
    ("2025-03-19", 18),  # after DST start (2025-03-09)
    ("2025-10-29", 18),  # before DST end (2025-11-02): still EDT
    ("2025-01-29", 19),  # winter
])
def test_t0_dst(d, utc_hour):
    t0 = et_to_utc_ns(d, "14:00:00")
    assert pd.Timestamp(t0, tz="UTC") == pd.Timestamp(f"{d} {utc_hour:02d}:00", tz="UTC")


# ------------------------------------------------------------------ bucketing
def test_minute_bucket_boundaries():
    t0 = et_to_utc_ns("2025-10-29", "14:00:00")
    ts = np.array([t0 - 1, t0, t0 + 60 * S - 1, t0 + 60 * S, t0 - 90 * NS_PER_MIN])
    assert bucket(ts, t0, NS_PER_MIN).tolist() == [-1, 0, 0, 1, -90]


# ------------------------------------------------------------------ MBP helpers
T0 = et_to_utc_ns("2025-10-29", "14:00:00")
START, END = T0 - 90 * NS_PER_MIN, T0 + 90 * NS_PER_MIN
TICK = 0.25


def mbp_rows(rows):
    """rows: list of (offset_s, bid, ask[, flags]). Builds raw MBP-10-like frame."""
    recs = []
    for r in rows:
        off, bid, ask = r[:3]
        flags = r[3] if len(r) > 3 else C.F_LAST
        rec = {"ts_recv": T0 + int(off * S), "ts_event": T0 + int(off * S) - 500_000, "flags": flags}
        for i in range(10):
            rec[f"bid_px_{i:02d}"] = bid - i * TICK
            rec[f"ask_px_{i:02d}"] = ask + i * TICK
            rec[f"bid_sz_{i:02d}"] = 10
            rec[f"ask_sz_{i:02d}"] = 20
        recs.append(rec)
    return reduce_mbp(pd.DataFrame(recs))


def test_time_weighted_spread_hand_example():
    # spread 1 tick for 15s, 2 ticks for 30s, 4 ticks for 15s
    rec = mbp_rows([(0, 100.0, 100.25), (15, 100.0, 100.5), (45, 100.0, 101.0)])
    out = mbp_minute(rec, T0, START, END, TICK, nontrading=[]).set_index("min_rel")
    assert out.loc[0, "spread_ticks_tw"] == pytest.approx((15 * 1 + 30 * 2 + 15 * 4) / 60)
    assert out.loc[0, "spread_ticks_eom"] == pytest.approx(4)
    assert out.loc[0, "depth_L1_tw"] == pytest.approx(30)
    assert out.loc[0, "depth_L5_tw"] == pytest.approx(150)
    assert out.loc[0, "book_imb_L5_tw"] == pytest.approx((50 - 100) / 150)
    assert out.loc[0, "n_updates"] == 3
    # state carries into the next minute
    assert out.loc[1, "spread_ticks_tw"] == pytest.approx(4)
    # before the first record there is no state
    assert np.isnan(out.loc[-1, "spread_ticks_tw"])
    assert sorted(out.index) == list(range(-90, 90))


def test_nontrading_mask_excluded():
    rec = mbp_rows([(0, 100.0, 100.25), (15, 100.0, 100.5), (45, 100.0, 101.0)])
    nt = [(T0 + 30 * S, T0 + 45 * S)]
    out = mbp_minute(rec, T0, START, END, TICK, nontrading=nt).set_index("min_rel")
    assert out.loc[0, "spread_ticks_tw"] == pytest.approx((15 * 1 + 15 * 2 + 15 * 4) / 45)
    assert out.loc[0, "sec_nontrading"] == pytest.approx(15)


def test_nontrading_record_not_eom():
    rec = mbp_rows([(0, 100.0, 100.25), (50, 100.0, 101.0)])
    nt = [(T0 + 40 * S, T0 + 70 * S)]
    out = mbp_minute(rec, T0, START, END, TICK, nontrading=nt).set_index("min_rel")
    assert out.loc[0, "spread_ticks_eom"] == pytest.approx(1)


def test_crossed_locked_excluded_and_counted():
    # record at 15s is locked (ask == bid)
    rec = mbp_rows([(0, 100.0, 100.25), (15, 100.0, 100.0), (45, 100.0, 101.0), (59, 100.0, 99.75)])
    out = mbp_minute(rec, T0, START, END, TICK, nontrading=[]).set_index("min_rel")
    assert out.loc[0, "spread_ticks_tw"] == pytest.approx((15 * 1 + 14 * 4) / 29)
    assert out.loc[0, "n_crossed"] == 2
    assert out.loc[0, "spread_ticks_eom"] == pytest.approx(4)  # last valid, not the crossed one


def test_only_f_last_sets_state():
    rec = mbp_rows([(0, 100.0, 100.25), (30, 100.0, 105.0, 0), (30, 100.0, 100.5)])
    out = mbp_minute(rec, T0, START, END, TICK, nontrading=[]).set_index("min_rel")
    assert out.loc[0, "spread_ticks_tw"] == pytest.approx(1.5)
    assert out.loc[0, "n_updates"] == 3


def test_second_table_range():
    rec = mbp_rows([(-400, 100.0, 100.25)])
    out = mbp_second(rec, T0, T0 - 300 * S, T0 + 300 * S, TICK, nontrading=[])
    assert out["sec_rel"].tolist() == list(range(-300, 300))
    assert (out["spread_ticks_tw"] == 1).all()


# ------------------------------------------------------------------ trades / OFI
def test_ofi_side_none_excluded():
    df = pd.DataFrame({
        "ts_recv": [T0 + 1 * S, T0 + 2 * S, T0 + 3 * S],
        "ts_event": [T0, T0, T0],
        "price": [100.0, 101.0, 102.0],
        "size": [3, 1, 5],
        "side": [C.SIDE_BID, C.SIDE_ASK, C.SIDE_NONE],
    })
    out = trades_minute(df, T0, START, END, nontrading=[]).set_index("min_rel")
    r = out.loc[0]
    assert (r.vol_buy, r.vol_sell, r.vol_side_none, r.n_trades) == (3, 1, 5, 3)
    assert r.ofi_trade == pytest.approx(0.5)
    assert r.vwap == pytest.approx((300 + 101 + 510) / 9)
    assert np.isnan(out.loc[1, "ofi_trade"])
    assert out.loc[1, "n_trades"] == 0


def test_ofi_nontrading_trades_excluded():
    df = pd.DataFrame({"ts_recv": [T0 + 1 * S, T0 + 20 * S], "ts_event": [T0, T0],
                       "price": [100.0, 100.0], "size": [3, 7], "side": [C.SIDE_BID, C.SIDE_ASK]})
    out = trades_minute(df, T0, START, END, nontrading=[(T0 + 10 * S, T0 + 30 * S)]).set_index("min_rel")
    assert out.loc[0, "vol_sell"] == 0 and out.loc[0, "n_trades_nontrading"] == 1
    assert out.loc[0, "ofi_trade"] == pytest.approx(1.0)


# ------------------------------------------------------------------ MBO
def mbo(rows):
    """rows: (offset_s or ns-int, action, side, price, size, order_id)"""
    return pd.DataFrame([{
        "ts_recv": T0 + (o if isinstance(o, int) and abs(o) > 10**6 else int(round(o * S))),
        "action": a, "side": sd, "price": px, "size": sz, "order_id": oid,
    } for o, a, sd, px, sz, oid in rows])


BBO = pd.DataFrame({"ts_recv": [T0 - 60 * S], "bid_px_00": [100.0], "ask_px_00": [101.0]})
TH = [1.0, 0.2, 0.1]


def fleeting_rows():
    A, Cc, M, F, B = C.ACTION_ADD, C.ACTION_CANCEL, C.ACTION_MODIFY, C.ACTION_FILL, C.SIDE_BID
    return [
        (1.0, A, B, 100.0, 1, 1), (1.5, Cc, B, 100.0, 1, 1),                 # cancel in 0.5s
        (2.0, A, B, 100.0, 1, 2), (2.1, M, B, 100.0, 2, 2),                  # modify in 0.1s
        (3.0, A, B, 99.0, 1, 3), (3 * S + S + 1, Cc, B, 99.0, 1, 3),         # cancel 1.000000001s
        (5.0, A, B, 100.0, 1, 4), (5.05, F, B, 100.0, 1, 4),                 # fill: not fleeting
        (6.0, Cc, C.SIDE_ASK, 101.0, 1, 99),                                  # left-censored
    ]


def test_fleeting_and_lifetime():
    acc = MBOAccumulator(T0, START, END, TH)
    acc.update(mbo(fleeting_rows()), BBO)
    out = acc.result().set_index("min_rel")
    r = out.loc[0]
    assert r.n_add == 4 and r.n_cancel == 3 and r.n_modify == 1 and r.n_fill == 1
    assert r.fleeting_share_1000ms == pytest.approx(2 / 4)
    assert r.fleeting_share_200ms == pytest.approx(1 / 4)
    assert r.fleeting_share_100ms == pytest.approx(1 / 4)
    assert r.n_left_censored_cancel == 1
    assert r.cancel_lifetime_med_ms == pytest.approx((500 + 1000.000001) / 2)
    assert r.n_add_best == 3 and r.n_add_away == 1
    assert r.n_cancel_bid == 2 and r.n_cancel_ask == 1
    assert r.cancel_add_ratio == pytest.approx(3 / 4)


def test_mbo_chunk_boundary_invariance():
    rows = fleeting_rows()
    whole = MBOAccumulator(T0, START, END, TH)
    whole.update(mbo(rows), BBO)
    split = MBOAccumulator(T0, START, END, TH)
    for i in range(0, len(rows), 3):
        split.update(mbo(rows[i:i + 3]), BBO)
    pd.testing.assert_frame_equal(whole.result(), split.result())


def test_at_best_uses_bbo_strictly_before():
    A, B = C.ACTION_ADD, C.SIDE_BID
    bbo = pd.DataFrame({"ts_recv": [T0 - 60 * S, T0 + 1 * S], "bid_px_00": [100.0, 99.0],
                        "ask_px_00": [101.0, 100.0]})
    # add at 99 exactly when BBO moves to 99: the BBO *before* is 100 -> away
    acc = MBOAccumulator(T0, START, END, TH)
    acc.update(mbo([(1.0, A, B, 99.0, 1, 7), (2.0, A, B, 99.0, 1, 8)]), bbo)
    r = acc.result().set_index("min_rel").loc[0]
    assert r.n_add_away == 1 and r.n_add_best == 1


# ------------------------------------------------------------------ status
def status_df(rows):
    return pd.DataFrame([{"ts_recv": T0 + int(o * S), "ts_event": T0 + int(o * S), "action": a,
                          "reason": 0, "trading_event": 0, "is_trading": it} for o, a, it in rows])


def test_nontrading_intervals():
    Y, N = C.TRISTATE_YES, C.TRISTATE_NO
    st = status_df([(-10 * 3600, C.STATUSACTION_TRADING, Y),
                    (10, C.STATUSACTION_PRE_OPEN, N), (40, C.STATUSACTION_TRADING, Y)])
    iv = nontrading_intervals(st, START, END)
    assert iv[["start_ns", "end_ns"]].values.tolist() == [[T0 + 10 * S, T0 + 40 * S]]
    vl = velocity_logic(st, START, END)
    assert vl["n_vl_events"] == 1 and vl["sec_vl"] == pytest.approx(30)


def test_nontrading_state_at_window_start():
    Y, N = C.TRISTATE_YES, C.TRISTATE_NO
    st = status_df([(-95 * 60, C.STATUSACTION_PRE_OPEN, N), (-80 * 60, C.STATUSACTION_TRADING, Y)])
    iv = nontrading_intervals(st, START, END)
    assert iv[["start_ns", "end_ns"]].values.tolist() == [[START, T0 - 80 * 60 * S]]


def test_sr3_quarterly_targets():
    """Gate 2 / Open issue #16: first 4 quarterly SR3 whose reference quarter starts on/after d."""
    import datetime as dt
    from p116.symbols import sr3_quarterly_targets, third_wed
    assert third_wed(2024, 9) == dt.date(2024, 9, 18)
    t = lambda d: list(sr3_quarterly_targets(dt.date.fromisoformat(d), dt.date.fromisoformat(d) + dt.timedelta(1), 4).raw_symbol)
    assert t("2024-06-12") == ["SR3U4", "SR3Z4", "SR3H5", "SR3M5"]
    assert t("2024-09-18") == ["SR3Z4", "SR3H5", "SR3M5", "SR3U5"]   # IMM Wednesday: Z4 still counts
    assert t("2024-09-19") == ["SR3H5", "SR3M5", "SR3U5", "SR3Z5"]
    assert t("2026-09-16") == ["SR3Z6", "SR3H7", "SR3M7", "SR3U7"]
