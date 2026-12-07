"""trade_cost_minute (specs §10.4): effective / realized spread and price impact per trade,
volume-weighted per minute.

Per trade i (Trades schema), d_i = +1 buyer-initiated (side Bid), -1 seller-initiated (side Ask):
  es_i   = 2 d_i (P_i - m0_i) / tick
  rs_h_i = 2 d_i (P_i - m_h_i) / tick
  pi_h_i = 2 d_i (m_h_i - m0_i) / tick         so es_i = rs_h_i + pi_h_i
m0_i  = BBO mid strictly before ts_recv (as-of backward, allow_exact_matches=False).
m_h_i = BBO mid at ts_recv + h (as-of backward, a record exactly at ts_recv + h counts).

Exclusions, one counter per trade, checked in this order (whole trade, es included):
  n_side_none        side = None
  n_excl_nontrading  trade time inside a non-trading interval
  n_excl_nostate     m0 comes from before the first valid BBO record (book state unknown, §10.5)
  n_excl_crossed     m0 state is crossed/locked (or a best price is missing)
Per horizon h (es unaffected), counted among trades that passed the above:
  n_excl_straddle_h  ts_recv < t0 <= ts_recv + h
  n_trunc_h          ts_recv + h >= data_end (end of the downloaded MBP-10 data)
  ts_recv + h inside non-trading, or m_h crossed/locked -> rs_h/pi_h NaN without a counter
  (visible as vol_used_es - vol_used_h).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import constants as C
from ..common import NS_PER_MIN, NS_PER_S
from .book import _grid, _nt_arrays, in_intervals
from .book_ext import first_valid_ts

HORIZONS = {"1s": 1, "5s": 5, "60s": 60}


def trade_cost_trades(trades: pd.DataFrame, bbo: pd.DataFrame, t0: int, data_end: int, tick: float,
                      nontrading, horizons=HORIZONS) -> pd.DataFrame:
    tr = trades.sort_values("ts_recv", kind="stable")
    ts = tr["ts_recv"].to_numpy().astype(np.int64)
    px = tr["price"].to_numpy(dtype=float)
    side = tr["side"].astype(str).to_numpy()
    d = np.where(side == C.SIDE_BID, 1.0, np.where(side == C.SIDE_ASK, -1.0, 0.0))
    tick = float(tick) if tick and np.isfinite(tick) and tick > 0 else np.nan

    b = bbo.sort_values("ts_recv", kind="stable")
    bt = b["ts_recv"].to_numpy(np.int64)
    bb, ba = b["bid_px_00"].to_numpy(float), b["ask_px_00"].to_numpy(float)
    good = np.isfinite(bb) & np.isfinite(ba) & (ba > bb)
    mid = (bb + ba) / 2
    fv = first_valid_ts(b, nontrading)
    nts, nte = _nt_arrays(nontrading)

    i0 = np.searchsorted(bt, ts, side="left") - 1
    has0 = i0 >= 0
    j0 = np.where(has0, i0, 0)
    known = has0 & (fv is not None) & (bt[j0] >= (fv if fv is not None else 0))
    excl = np.full(len(ts), "", dtype=object)
    excl[d == 0] = "side_none"
    rest = excl == ""
    nt = in_intervals(ts, nts, nte)
    excl[rest & nt] = "nontrading"
    rest = excl == ""
    excl[rest & ~known] = "nostate"
    rest = excl == ""
    excl[rest & ~good[j0]] = "crossed"
    ok = excl == ""
    m0 = np.where(ok, mid[j0], np.nan)
    out = pd.DataFrame({"ts_recv": ts, "size": tr["size"].to_numpy(dtype=float), "d": d, "excl": excl})
    out["es"] = 2 * d * (px - m0) / tick
    for k, h in horizons.items():
        th = ts + h * NS_PER_S
        ih = np.searchsorted(bt, th, side="right") - 1
        jh = np.where(ih >= 0, ih, 0)
        strad = ok & (ts < t0) & (th >= t0)
        trunc = ok & (th >= data_end)
        use = ok & ~strad & ~trunc & ~in_intervals(th, nts, nte) & (ih >= 0) & good[jh]
        mh = np.where(use, mid[jh], np.nan)
        out[f"rs_{k}"] = 2 * d * (px - mh) / tick
        out[f"pi_{k}"] = 2 * d * (mh - m0) / tick
        out[f"straddle_{k}"] = strad
        out[f"trunc_{k}"] = trunc
    return out


def trade_cost_minute(trades: pd.DataFrame, bbo: pd.DataFrame, t0: int, out_start: int, out_end: int,
                      data_end: int, tick: float, nontrading, horizons=HORIZONS) -> pd.DataFrame:
    grid = _grid(t0, out_start, out_end, NS_PER_MIN)
    nb, lo = len(grid), grid[0]
    res = pd.DataFrame({"min_rel": grid})
    p = trade_cost_trades(trades, bbo, t0, data_end, tick, nontrading, horizons) if len(trades) else None
    if p is not None:
        p = p[(p.ts_recv >= out_start) & (p.ts_recv < out_end)]
    if p is None or p.empty:
        p = pd.DataFrame({"ts_recv": pd.Series(dtype=np.int64), "size": pd.Series(dtype=float),
                          "excl": pd.Series(dtype=object), "es": pd.Series(dtype=float),
                          **{f"{a}_{k}": pd.Series(dtype=float if a in ("rs", "pi") else bool)
                             for k in horizons for a in ("rs", "pi", "straddle", "trunc")}})
    bk = ((p["ts_recv"].to_numpy(np.int64) - t0) // NS_PER_MIN - lo).astype(np.int64)
    sz = p["size"].to_numpy(float)

    def vw(v):
        v = np.asarray(v, float)
        m = np.isfinite(v)
        vol = np.bincount(bk[m], weights=sz[m], minlength=nb)
        num = np.bincount(bk[m], weights=sz[m] * v[m], minlength=nb)
        return np.where(vol > 0, num / np.where(vol > 0, vol, 1), np.nan), vol

    def cnt(mask):
        return np.bincount(bk[np.asarray(mask, bool)], minlength=nb).astype(np.int64)

    res["es_vw"], res["vol_used_es"] = vw(p["es"])
    for k in horizons:
        res[f"rs_{k}_vw"], res[f"vol_used_{k}"] = vw(p[f"rs_{k}"])
        res[f"pi_{k}_vw"], _ = vw(p[f"pi_{k}"])
    ex = p["excl"].to_numpy()
    res["n_side_none"] = cnt(ex == "side_none")
    res["n_excl_nontrading"] = cnt(ex == "nontrading")
    res["n_excl_crossed"] = cnt(ex == "crossed")
    res["n_excl_nostate"] = cnt(ex == "nostate")
    for k in horizons:
        res[f"n_excl_straddle_{k}"] = cnt(p[f"straddle_{k}"])
    for k in horizons:
        res[f"n_trunc_{k}"] = cnt(p[f"trunc_{k}"])
    order = (["min_rel", "es_vw"] + [f"rs_{k}_vw" for k in horizons] + [f"pi_{k}_vw" for k in horizons]
             + ["vol_used_es"] + [f"vol_used_{k}" for k in horizons]
             + ["n_side_none", "n_excl_nontrading", "n_excl_crossed", "n_excl_nostate"]
             + [f"n_excl_straddle_{k}" for k in horizons] + [f"n_trunc_{k}" for k in horizons])
    return res[order]
