"""v1.1 unit tests (specs §10.8), synthetic data. Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from p116 import constants as C
from p116.common import NS_PER_MIN, NS_PER_S, et_to_utc_ns
from p116.features.book import bbo_events, reduce_mbp
from p116.features.book_ext import BookExtReducer, book_ext_minute
from p116.features.mbo_second import mbo_second
from p116.features.trade_cost import trade_cost_minute, trade_cost_trades
from p116.v11 import bf_windows

S = NS_PER_S
T0 = et_to_utc_ns("2025-10-29", "14:00:00")
TICK = 0.25
NAN = np.nan


# ------------------------------------------------------------------ builders
def levels(rows):
    """rows: list of dicts with off (s), bid, ask (lists of level prices, NaN = empty level),
    bsz, asz (lists of sizes), optional flags. Lists shorter than 10 are padded as empty levels."""
    n = len(rows)
    out = {"ts_recv": np.zeros(n, np.int64), "flags": np.zeros(n, np.int64),
           "bid_px": np.full((n, 10), NAN), "ask_px": np.full((n, 10), NAN),
           "bid_sz": np.zeros((n, 10)), "ask_sz": np.zeros((n, 10))}
    for i, r in enumerate(rows):
        out["ts_recv"][i] = T0 + int(round(r["off"] * S))
        out["flags"][i] = r.get("flags", C.F_LAST)
        for k in ("bid", "ask"):
            px, sz = r[k], r[k[0] + "sz"]
            out[f"{k}_px"][i, :len(px)] = px
            out[f"{k}_sz"][i, :len(sz)] = sz
    return out


def ladder(off, bid0, ask0, bsz=10, asz=10, n=10, flags=C.F_LAST):
    return {"off": off, "flags": flags,
            "bid": [bid0 - k * TICK for k in range(n)], "bsz": [bsz] * n,
            "ask": [ask0 + k * TICK for k in range(n)], "asz": [asz] * n}


def bbo(rows):
    """rows: (off_s, bid, ask, bid_sz, ask_sz)"""
    return pd.DataFrame({"ts_recv": [T0 + int(round(r[0] * S)) for r in rows],
                         "bid_px_00": [r[1] for r in rows], "ask_px_00": [r[2] for r in rows],
                         "bid_sz_00": [r[3] for r in rows], "ask_sz_00": [r[4] for r in rows]})


def one_min(df, m):
    return df.set_index("min_rel").loc[m]


# ------------------------------------------------------------------ 10.1 bbo_events with size
def test_bbo_events_carries_l1_sizes():
    recs = []
    for off, flags in [(1, C.F_LAST), (2, 0), (3, C.F_LAST)]:
        r = {"ts_recv": T0 + off * S, "ts_event": T0 + off * S, "flags": flags}
        for i in range(10):
            r[f"bid_px_{i:02d}"], r[f"ask_px_{i:02d}"] = 100 - i * TICK, 100.25 + i * TICK
            r[f"bid_sz_{i:02d}"], r[f"ask_sz_{i:02d}"] = 3 + i + off, 7 + i
        recs.append(r)
    b = bbo_events(reduce_mbp(pd.DataFrame(recs)))
    assert list(b.columns) == ["ts_recv", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]
    assert b["bid_sz_00"].tolist() == [4, 6] and b["ask_sz_00"].tolist() == [7, 7]


# ------------------------------------------------------------------ 10.3 multi-level OFI
def _ofi_book():
    # level 1 path: bid up / unchanged / down; level 2 present only in the first two records
    r0 = {"off": 10, "bid": [100.00, 99.75], "bsz": [10, 1], "ask": [100.25, 100.50], "asz": [20, 1]}
    r1 = {"off": 20, "bid": [100.25, 100.00], "bsz": [5, 1], "ask": [100.50, 100.75], "asz": [7, 1]}
    r2 = {"off": 30, "bid": [100.25], "bsz": [8], "ask": [100.50], "asz": [4]}
    r3 = {"off": 60, "bid": [100.00], "bsz": [9], "ask": [100.50], "asz": [4]}  # exactly t0+60s -> minute 1
    return levels([r0, r1, r2, r3])


def test_ofi_levels_hand_example():
    f = book_ext_minute(_ofi_book(), T0, T0, T0 + 2 * NS_PER_MIN, TICK, [])
    m0, m1 = one_min(f, 0), one_min(f, 1)
    # (r0,r1): bid up +5, ask up +20 -> 25 ; (r1,r2): bid same 8-5, ask same -4+7 -> 6 ; (r2,r3): bid down -8
    assert m0["ofi_l1"] == 31 and m1["ofi_l1"] == -8
    # level 2: only (r0,r1) has both prices: bid up +1, ask up +1; empty slots skipped
    assert m0["ofi_l2"] == 2 and m1["ofi_l2"] == 0
    assert m0["ofi_l3"] == 0
    assert m0["n_ofi_pairs"] == 2 and m1["n_ofi_pairs"] == 1


def test_ofi_pair_dropped_when_either_record_crossed_or_nontrading():
    rows = [ladder(10, 100.00, 100.25, 10, 10, n=1), ladder(20, 100.25, 100.25, 10, 10, n=1),  # locked
            ladder(30, 100.00, 100.25, 12, 10, n=1), ladder(40, 100.00, 100.25, 15, 10, n=1),
            ladder(50, 100.00, 100.25, 17, 10, n=1)]
    nt = [(T0 + 45 * S, T0 + 55 * S)]  # record at 50s is non-trading
    f = book_ext_minute(levels(rows), T0, T0, T0 + NS_PER_MIN, TICK, nt)
    m0 = one_min(f, 0)
    # only (r2,r3) survives: bid same +15-12 = 3, ask same -10+10 = 0
    assert m0["n_ofi_pairs"] == 1 and m0["ofi_l1"] == 3


def test_reducer_is_chunk_invariant():
    lv = _ofi_book()
    one = BookExtReducer(T0, T0, T0 + 2 * NS_PER_MIN, TICK, [])
    one.update(lv)
    two = BookExtReducer(T0, T0, T0 + 2 * NS_PER_MIN, TICK, [])
    for sl in (slice(0, 2), slice(2, 4)):
        two.update({k: v[sl] for k, v in lv.items()})
    pd.testing.assert_frame_equal(one.result()[0], two.result()[0])


# ------------------------------------------------------------------ 10.3 queue imbalance
def test_qimb_l1_time_weighted_hand_example():
    rows = [ladder(-5, 100, 100.25, 30, 10, n=1),   # qimb +0.5 for [0,20)
            ladder(20, 100, 100.25, 10, 10, n=1),   # 0 for [20,30)
            ladder(30, 100, 100.25, 20, 60, n=1)]   # -0.5 for [30,60)
    f = book_ext_minute(levels(rows), T0, T0, T0 + NS_PER_MIN, TICK, [])
    m0 = one_min(f, 0)
    assert m0["qimb_l1_tw"] == pytest.approx((20 * 0.5 + 10 * 0 + 30 * -0.5) / 60)
    assert m0["qimb_l1_eom"] == pytest.approx(-0.5)
    assert m0["l1_bid_sz_tw"] == pytest.approx((20 * 30 + 10 * 10 + 30 * 20) / 60)
    assert m0["l1_ask_sz_tw"] == pytest.approx((20 * 10 + 10 * 10 + 30 * 60) / 60)
    assert m0["sec_unknown_state"] == 0


def test_unknown_state_before_first_valid_record():
    rows = [ladder(30, 100, 100.25, 30, 10, n=1)]
    f = book_ext_minute(levels(rows), T0, T0, T0 + NS_PER_MIN, TICK, [])
    m0 = one_min(f, 0)
    assert m0["sec_unknown_state"] == pytest.approx(30)
    assert m0["qimb_l1_tw"] == pytest.approx(0.5)  # only the known 30 s count


# ------------------------------------------------------------------ 10.3 book slope
def test_slope_matches_analytic_uniform_book():
    # one record inside the minute (eom = last valid record *in* the minute, as in mbp_minute)
    f = book_ext_minute(levels([ladder(1, 100.00, 100.25, 10, 10)]), T0, T0, T0 + NS_PER_MIN, TICK, [])
    k = np.arange(1, 11)
    expect = (10 * k * (k - 0.5)).sum() / ((k - 0.5) ** 2).sum()  # dist = k - 0.5 ticks, cum = 10k
    m0 = one_min(f, 0)
    for c in ("slope_bid_tw", "slope_ask_tw", "slope_bid_eom", "slope_ask_eom"):
        assert m0[c] == pytest.approx(expect), c
    assert m0["n_slope_invalid"] == 0


def test_slope_nan_with_fewer_than_three_levels():
    f = book_ext_minute(levels([ladder(5, 100.00, 100.25, 10, 10, n=2)]), T0, T0, T0 + NS_PER_MIN, TICK, [])
    m0 = one_min(f, 0)
    assert np.isnan(m0["slope_bid_tw"]) and np.isnan(m0["slope_ask_eom"])
    assert m0["n_slope_invalid"] == 1


# ------------------------------------------------------------------ 10.4 trade cost
T = 100  # seconds after t0 -> minute 1, far from t0
BBO_TC = bbo([(T - 10, 100.00, 100.50, 5, 5),     # mid 100.25
              (T + 3, 100.25, 100.75, 5, 5),      # mid 100.50
              (T + 30, 100.50, 101.00, 5, 5)])    # mid 100.75


def trades(rows):
    """rows: (off_s, price, size, side)"""
    return pd.DataFrame({"ts_recv": [T0 + int(round(r[0] * S)) for r in rows], "price": [r[1] for r in rows],
                         "size": [r[2] for r in rows], "side": [r[3] for r in rows]})


TR = trades([(T, 100.50, 2, C.SIDE_BID), (T + 2, 100.00, 1, C.SIDE_ASK), (T + 4, 100.25, 7, C.SIDE_NONE)])
END = T0 + 10 * NS_PER_MIN


def test_trade_cost_buyer_and_seller_initiated():
    p = trade_cost_trades(TR, BBO_TC, T0, END, TICK, []).set_index("ts_recv")
    buy, sell = p.loc[T0 + T * S], p.loc[T0 + (T + 2) * S]
    assert buy["es"] == pytest.approx(2)            # 2*(100.50-100.25)/0.25
    assert buy["rs_1s"] == pytest.approx(2) and buy["pi_1s"] == pytest.approx(0)
    assert buy["rs_5s"] == pytest.approx(0) and buy["pi_5s"] == pytest.approx(2)
    assert buy["rs_60s"] == pytest.approx(-2) and buy["pi_60s"] == pytest.approx(4)
    assert sell["es"] == pytest.approx(2)           # -2*(100.00-100.25)/0.25
    # m_1s at exactly the T+3 update: as-of backward is inclusive at ts+h
    assert sell["rs_1s"] == pytest.approx(4) and sell["pi_1s"] == pytest.approx(-2)


def test_trade_cost_identity_es_equals_rs_plus_pi():
    p = trade_cost_trades(TR, BBO_TC, T0, END, TICK, [])
    for h in ("1s", "5s", "60s"):
        ok = p[f"rs_{h}"].notna()
        assert ok.sum() == 2
        assert np.max(np.abs(p.loc[ok, "es"] - p.loc[ok, f"rs_{h}"] - p.loc[ok, f"pi_{h}"])) < 1e-9


def test_trade_cost_minute_volume_weighting_and_side_none():
    f = trade_cost_minute(TR, BBO_TC, T0, T0, END, END, TICK, [])
    m = one_min(f, 1)
    assert m["es_vw"] == pytest.approx((2 * 2 + 1 * 2) / 3)
    assert m["rs_1s_vw"] == pytest.approx((2 * 2 + 1 * 4) / 3)
    assert m["pi_1s_vw"] == pytest.approx((2 * 0 + 1 * -2) / 3)
    assert m["vol_used_es"] == 3 and m["vol_used_1s"] == 3
    assert m["n_side_none"] == 1


def test_trade_cost_straddle_t0_excluded():
    b = bbo([(-10, 100.00, 100.50, 5, 5), (0.2, 101.00, 101.50, 5, 5)])
    tr = trades([(-0.5, 100.50, 1, C.SIDE_BID), (-1.5, 100.50, 1, C.SIDE_BID)])
    p = trade_cost_trades(tr, b, T0, END, TICK, []).set_index("ts_recv")
    a, z = p.loc[T0 - S // 2], p.loc[T0 - 3 * S // 2]
    assert np.isnan(a["rs_1s"]) and np.isnan(a["pi_1s"]) and a["es"] == pytest.approx(2)
    assert np.isfinite(z["rs_1s"]) and np.isnan(z["rs_5s"])
    f = trade_cost_minute(tr, b, T0, T0 - NS_PER_MIN, T0 + NS_PER_MIN, END, TICK, [])
    m = one_min(f, -1)
    assert m["n_excl_straddle_1s"] == 1 and m["n_excl_straddle_5s"] == 2 and m["n_excl_straddle_60s"] == 2


def test_trade_cost_truncated_at_data_end():
    data_end = T0 + (T + 30) * S
    p = trade_cost_trades(TR, BBO_TC, T0, data_end, TICK, []).set_index("ts_recv")
    assert np.isnan(p.loc[T0 + T * S, "rs_60s"]) and np.isfinite(p.loc[T0 + T * S, "rs_5s"])
    f = trade_cost_minute(TR, BBO_TC, T0, T0, END, data_end, TICK, [])
    assert one_min(f, 1)["n_trunc_60s"] == 2 and one_min(f, 1)["n_trunc_5s"] == 0


def test_trade_cost_exclusions_nontrading_crossed_nostate():
    b = bbo([(10, 100.00, 100.50, 5, 5), (20, 100.50, 100.50, 5, 5), (30, 100.00, 100.50, 5, 5)])
    tr = trades([(5, 100.5, 1, C.SIDE_BID),    # before first valid state
                 (25, 100.5, 1, C.SIDE_BID),   # m0 locked
                 (41, 100.5, 1, C.SIDE_BID),   # inside non-trading
                 (50, 100.5, 1, C.SIDE_BID)])  # fine
    nt = [(T0 + 40 * S, T0 + 42 * S)]
    f = trade_cost_minute(tr, b, T0, T0, T0 + NS_PER_MIN, END, TICK, nt)
    m = one_min(f, 0)
    assert (m["n_excl_nostate"], m["n_excl_crossed"], m["n_excl_nontrading"]) == (1, 1, 1)
    assert m["vol_used_es"] == 1


# ------------------------------------------------------------------ 10.2 mbo_second
def mbo(rows):
    """rows: (off_s, action, side, price, size)"""
    return pd.DataFrame({"ts_recv": [T0 + int(round(r[0] * S)) for r in rows], "action": [r[1] for r in rows],
                         "side": [r[2] for r in rows], "price": [r[3] for r in rows], "size": [r[4] for r in rows]})


A_, CX, F_ = C.ACTION_ADD, C.ACTION_CANCEL, C.ACTION_FILL
B_, K_ = C.SIDE_BID, C.SIDE_ASK
OUT = (T0 - 60 * S, T0 + 60 * S)


def test_mbo_second_cancel_intensity_hand_example():
    b = bbo([(-70, 100.00, 100.25, 10, 20)])
    m = mbo([(-60, CX, B_, 100.00, 4), (-59.9, CX, K_, 100.25, 5), (-59.8, CX, B_, 99.75, 3),
             (-59.5, A_, B_, 100.00, 2), (-59.4, F_, B_, 100.00, 1),
             (-59, CX, B_, 100.00, 1)])  # exactly on the next second boundary -> sec -59
    nm = pd.Series({-60: 11, -59: 3})
    f = mbo_second(m, b, nm, T0, *OUT, []).set_index("sec_rel")
    s = f.loc[-60]
    assert (s["n_cancel_best_bid"], s["qty_cancel_best_bid"]) == (1, 4)
    assert (s["n_cancel_best_ask"], s["qty_cancel_best_ask"]) == (1, 5)
    assert (s["n_add_best_bid"], s["qty_add_best_bid"], s["n_add_best_ask"]) == (1, 2, 0)
    assert s["l1_bid_sz_start"] == 10 and s["l1_ask_sz_start"] == 20
    assert s["cancel_int_bid"] == pytest.approx(0.4) and s["cancel_int_ask"] == pytest.approx(0.25)
    assert s["cancel_int"] == pytest.approx(9 / 30)
    assert (s["n_mbo_all"], s["n_mbo_fill"], s["n_mbo_trade"], s["n_mbp10_all"]) == (5, 1, 0, 11)
    assert f.loc[-59, "n_cancel_best_bid"] == 1 and f.loc[-59, "n_mbo_all"] == 1
    assert len(f) == 120 and f.index.min() == -60 and f.index.max() == 59


def test_mbo_second_zero_l1_size_gives_nan_intensity():
    b = bbo([(-70, 100.00, 100.25, 0, 20)])
    m = mbo([(-60, CX, B_, 100.00, 4), (-59.9, CX, K_, 100.25, 5)])
    s = mbo_second(m, b, None, T0, *OUT, []).set_index("sec_rel").loc[-60]
    assert np.isnan(s["cancel_int_bid"])
    assert s["cancel_int_ask"] == pytest.approx(0.25) and s["cancel_int"] == pytest.approx(9 / 20)


def test_mbo_second_at_best_uses_bbo_strictly_before_record():
    b = bbo([(-70, 100.00, 100.25, 10, 20), (-30, 100.25, 100.50, 10, 20)])
    m = mbo([(-30, CX, B_, 100.00, 4)])  # same instant as the BBO update: old BBO applies -> at best
    s = mbo_second(m, b, None, T0, *OUT, []).set_index("sec_rel").loc[-30]
    assert s["n_cancel_best_bid"] == 1


def test_mbo_second_unknown_state_and_nontrading_flag():
    b = bbo([(-30.5, 100.00, 100.25, 10, 20)])
    f = mbo_second(mbo([]), b, None, T0, *OUT, [(T0 + 10 * S + 500_000_000, T0 + 11 * S)]).set_index("sec_rel")
    assert np.isnan(f.loc[-31, "l1_bid_sz_start"]) and f.loc[-30, "l1_bid_sz_start"] == 10
    assert f.loc[10, "nontrading_flag"] == 1 and f.loc[11, "nontrading_flag"] == 0
    assert f["n_mbp10_all"].sum() == 0


# ------------------------------------------------------------------ 10.5 backfill windows across DST
@pytest.mark.parametrize("d,utc_hour", [("2019-03-20", 18), ("2020-11-05", 19), ("2025-03-19", 18),
                                        ("2025-10-29", 18)])
def test_backfill_windows_utc(d, utc_hour):
    w = bf_windows(d)
    ts = lambda x: pd.Timestamp(x, tz="UTC").value
    h0 = f"{d} {utc_hour - 1:02d}"
    h1 = f"{d} {utc_hour:02d}"
    assert w["mbp-10"] == (ts(f"{h0}:25"), ts(f"{h1}:31"))
    assert w["trades"] == (ts(f"{h0}:30"), ts(f"{h1}:30"))
    assert w["mbo"] == (ts(f"{h0}:58:30"), ts(f"{h1}:01"))


# ------------------------------------------------------------------ 10.5 backfill date selection
def test_backfill_pending_dates(tmp_path):
    from p116.backfill import pending_dates
    log = pd.DataFrame({"date": ["2024-01-31"] * 3 + ["2024-03-20"] * 3 + ["2024-05-01"] * 2,
                        "schema": ["mbp-10", "trades", "mbo"] * 2 + ["mbp-10", "trades"],
                        "status": ["done"] * 3 + ["done", "done", "error"] + ["done", "done"]})
    # 2024-01-31 already has all three new tables -> nothing to do
    for t in ("mbo_second", "book_ext_minute", "trade_cost_minute"):
        p = tmp_path / t / "year=2024"
        p.mkdir(parents=True)
        (p / "part-2024-01-31_bf.parquet").write_bytes(b"x")
    log.loc[len(log)] = ["2024-03-20", "mbo", "done"]  # retried mbo: last status counts
    assert pending_dates(log, tmp_path) == ["2024-03-20"]
    (tmp_path / "book_ext_minute" / "year=2024" / "part-2024-01-31_bf.parquet").unlink()
    assert pending_dates(log, tmp_path) == ["2024-01-31", "2024-03-20"]
