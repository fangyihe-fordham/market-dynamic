"""mbo_second (specs §10.2): per-second cancel intensity at the best quote, plus activity counts.

- sec_rel = floor((ts_recv - t0) / 1s); a record exactly on a second boundary belongs to the later second.
- at_best as in §5.5: BBO strictly before the MBO record (as-of backward, allow_exact_matches=False);
  bid at_best if price >= best bid, ask at_best if price <= best ask.
- l1_*_sz_start: BBO sizes at the second's start instant (as-of backward; a record exactly at the
  start counts). NaN while the book state is unknown (before the first valid BBO record, §10.5).
- cancel_int_bid = qty_cancel_best_bid / l1_bid_sz_start (NaN if the denominator is 0 or missing);
  cancel_int = (qty_cancel_best_bid + qty_cancel_best_ask) / (l1_bid_sz_start + l1_ask_sz_start).
- qty_* = the record's `size` field (same as mbo_minute.qty_cancel).
- n_mbp10_all = all MBP-10 records in the second (passed in by the caller).
- nontrading_flag = 1 if any part of the second lies inside a non-trading interval.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import constants as C
from ..common import NS_PER_S
from .book import _grid
from .book_ext import first_valid_ts

A, CX, F, T = C.ACTION_ADD, C.ACTION_CANCEL, C.ACTION_FILL, C.ACTION_TRADE
BID, ASK = C.SIDE_BID, C.SIDE_ASK
COLS = ["sec_rel", "n_add_best_bid", "n_add_best_ask", "n_cancel_best_bid", "n_cancel_best_ask",
        "qty_add_best_bid", "qty_add_best_ask", "qty_cancel_best_bid", "qty_cancel_best_ask",
        "l1_bid_sz_start", "l1_ask_sz_start", "cancel_int_bid", "cancel_int_ask", "cancel_int",
        "n_mbo_all", "n_mbo_fill", "n_mbo_trade", "n_mbp10_all", "nontrading_flag"]


def mbo_second(mbo: pd.DataFrame, bbo: pd.DataFrame, n_mbp_sec, t0: int, out_start: int, out_end: int,
               nontrading) -> pd.DataFrame:
    grid = _grid(t0, out_start, out_end, NS_PER_S)
    nb, lo = len(grid), grid[0]
    b = bbo.sort_values("ts_recv", kind="stable")
    bt = b["ts_recv"].to_numpy(np.int64)
    bbid, bask = b["bid_px_00"].to_numpy(float), b["ask_px_00"].to_numpy(float)
    bbsz, basz = b["bid_sz_00"].to_numpy(float), b["ask_sz_00"].to_numpy(float)

    res = pd.DataFrame({"sec_rel": grid})
    if len(mbo):
        ts = mbo["ts_recv"].to_numpy().astype(np.int64)
        w = (ts >= out_start) & (ts < out_end)
        m = mbo.loc[w]
        ts = ts[w]
    else:
        m, ts = mbo, np.empty(0, np.int64)
    act = m["action"].astype(str).to_numpy() if len(m) else np.empty(0, str)
    side = m["side"].astype(str).to_numpy() if len(m) else np.empty(0, str)
    px = m["price"].to_numpy(dtype=float) if len(m) else np.empty(0)
    sz = m["size"].to_numpy(dtype=float) if len(m) else np.empty(0)
    i = np.searchsorted(bt, ts, side="left") - 1
    j = np.where(i >= 0, i, 0)
    bb = np.where(i >= 0, bbid[j] if len(bt) else np.nan, np.nan)
    ba = np.where(i >= 0, bask[j] if len(bt) else np.nan, np.nan)
    with np.errstate(invalid="ignore"):
        best_bid = (side == BID) & (px >= bb)
        best_ask = (side == ASK) & (px <= ba)
    sk = ((ts - t0) // NS_PER_S - lo).astype(np.int64)

    def cnt(mask, w=None):
        mask = np.asarray(mask, bool)
        r = np.bincount(sk[mask], weights=None if w is None else w[mask], minlength=nb)
        return r if w is not None else r.astype(np.int64)

    for a, name in ((A, "add"), (CX, "cancel")):
        res[f"n_{name}_best_bid"] = cnt((act == a) & best_bid)
        res[f"n_{name}_best_ask"] = cnt((act == a) & best_ask)
    for a, name in ((A, "add"), (CX, "cancel")):
        res[f"qty_{name}_best_bid"] = cnt((act == a) & best_bid, sz)
        res[f"qty_{name}_best_ask"] = cnt((act == a) & best_ask, sz)

    starts = t0 + grid * NS_PER_S
    k = np.searchsorted(bt, starts, side="right") - 1
    fv = first_valid_ts(b, nontrading)
    known = (k >= 0) & (fv is not None) & (starts >= (fv if fv is not None else 0))
    kk = np.where(k >= 0, k, 0)
    res["l1_bid_sz_start"] = np.where(known, bbsz[kk] if len(bt) else np.nan, np.nan)
    res["l1_ask_sz_start"] = np.where(known, basz[kk] if len(bt) else np.nan, np.nan)
    lb, la = res["l1_bid_sz_start"].to_numpy(float), res["l1_ask_sz_start"].to_numpy(float)
    qb, qa = res["qty_cancel_best_bid"].to_numpy(float), res["qty_cancel_best_ask"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        res["cancel_int_bid"] = np.where(lb > 0, qb / np.where(lb > 0, lb, 1), np.nan)
        res["cancel_int_ask"] = np.where(la > 0, qa / np.where(la > 0, la, 1), np.nan)
        den = lb + la
        res["cancel_int"] = np.where(den > 0, (qb + qa) / np.where(den > 0, den, 1), np.nan)

    res["n_mbo_all"] = cnt(np.ones(len(ts), bool))
    res["n_mbo_fill"] = cnt(act == F)
    res["n_mbo_trade"] = cnt(act == T)
    if n_mbp_sec is None:
        res["n_mbp10_all"] = 0
    else:
        res["n_mbp10_all"] = pd.Series(n_mbp_sec).reindex(grid).fillna(0).astype(np.int64).to_numpy()
    flag = np.zeros(nb, np.int64)
    for s, e in (nontrading or []):
        a = max((int(s) - t0) // NS_PER_S, grid[0])
        z = min(-((t0 - int(e)) // NS_PER_S) - 1, grid[-1])  # last second with start < e
        if z >= a:
            flag[a - lo:z - lo + 1] = 1
    res["nontrading_flag"] = flag
    return res[COLS]
