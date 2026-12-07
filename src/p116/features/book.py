"""MBP-10 book features: mbp_minute (specs §5.1) and mbp_second (§5.2).

Conventions
- Only F_LAST records set book state. A state holds from its ts_recv until the
  next F_LAST record (or end of window).
- A state/record is *valid* when both best prices exist and ask > bid, and it is
  not inside a non-trading interval. Crossed/locked (ask <= bid) are excluded and
  counted (n_crossed counts F_LAST records).
- Bucketing on ts_recv: bucket = floor((ts_recv - t0) / size); end exclusive.
- rv_1s: mid sampled at minute_start + k s, k = 0..60, using the last valid
  F_LAST record strictly before the sample instant; sum of squared log returns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import constants as C
from ..common import NS_PER_MIN, NS_PER_S

LEVELS = (1, 5, 10)


def reduce_mbp(df: pd.DataFrame) -> pd.DataFrame:
    """Shrink a raw MBP-10 to_df frame to the columns the features need."""
    out = pd.DataFrame({
        "ts_recv": df["ts_recv"].to_numpy().astype(np.int64),
        "ts_event": df["ts_event"].to_numpy().astype(np.int64),
        "flags": df["flags"].to_numpy().astype(np.int64),
        "bid_px": df["bid_px_00"].to_numpy(dtype=float),
        "ask_px": df["ask_px_00"].to_numpy(dtype=float),
    })
    for n in LEVELS:
        out[f"bid_d{n}"] = df[C.BID_SZ[:n]].sum(axis=1).to_numpy(dtype=float)
        out[f"ask_d{n}"] = df[C.ASK_SZ[:n]].sum(axis=1).to_numpy(dtype=float)
    return out


def _nt_arrays(nontrading):
    if nontrading is None or len(nontrading) == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    iv = sorted((int(s), int(e)) for s, e in nontrading)
    return np.array([s for s, _ in iv], np.int64), np.array([e for _, e in iv], np.int64)


def in_intervals(x: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    if len(starts) == 0:
        return np.zeros(len(x), bool)
    i = np.searchsorted(starts, x, side="right") - 1
    ok = i >= 0
    out = np.zeros(len(x), bool)
    out[ok] = x[ok] < ends[i[ok]]
    return out


def _grid(t0, start, end, size):
    lo = (start - t0) // size
    hi = -((t0 - end) // size)  # ceil
    return np.arange(lo, hi, dtype=np.int64)


def book_features(rec: pd.DataFrame, t0: int, start: int, end: int, size: int,
                  tick: float, nontrading, rv: bool = False) -> pd.DataFrame:
    rec = rec.sort_values("ts_recv", kind="stable")
    grid = _grid(t0, start, end, size)
    nb, lo = len(grid), grid[0]
    nts, nte = _nt_arrays(nontrading)
    tick = float(tick) if tick and np.isfinite(tick) and tick > 0 else np.nan

    ts_all = rec["ts_recv"].to_numpy(np.int64)
    is_last = (rec["flags"].to_numpy(np.int64) & C.F_LAST) != 0
    L = rec[is_last]
    lt = L["ts_recv"].to_numpy(np.int64)
    bid, ask = L["bid_px"].to_numpy(float), L["ask_px"].to_numpy(float)
    has_both = np.isfinite(bid) & np.isfinite(ask)
    crossed = has_both & (ask <= bid)
    good = has_both & ~crossed
    x = {
        "spread_ticks": (ask - bid) / tick,
        "mid": (ask + bid) / 2,
        "bid_depth_L5": L["bid_d5"].to_numpy(float),
        "ask_depth_L5": L["ask_d5"].to_numpy(float),
    }
    for n in LEVELS:
        x[f"depth_L{n}"] = L[f"bid_d{n}"].to_numpy(float) + L[f"ask_d{n}"].to_numpy(float)
    tot5 = x["bid_depth_L5"] + x["ask_depth_L5"]
    with np.errstate(invalid="ignore", divide="ignore"):
        x["book_imb_L5"] = (x["bid_depth_L5"] - x["ask_depth_L5"]) / tot5

    # ---- time-weighted over elementary intervals
    edges = t0 + np.append(grid, grid[-1] + 1) * size
    inside = lambda a: a[(a > start) & (a < end)]
    bp = np.unique(np.concatenate([edges, inside(lt), inside(nts), inside(nte)]))
    b0, dur = bp[:-1], np.diff(bp).astype(float)
    sidx = np.searchsorted(lt, b0, side="right") - 1
    nt_iv = in_intervals(b0, nts, nte)
    valid_iv = (sidx >= 0) & ~nt_iv
    valid_iv[valid_iv] &= good[sidx[valid_iv]]
    bk = ((b0 - t0) // size - lo).astype(np.int64)
    w = np.where(valid_iv, dur, 0.0)
    wsum = np.bincount(bk, weights=w, minlength=nb)
    out = {"rel": grid}
    tw_cols = ["spread_ticks", "depth_L1", "depth_L5", "depth_L10", "bid_depth_L5", "ask_depth_L5", "book_imb_L5"]
    si = np.where(valid_iv, sidx, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        for c in tw_cols:
            v = np.where(valid_iv, x[c][si] if len(lt) else 0.0, 0.0)
            if c == "book_imb_L5":  # both sides empty: contributes 0 rather than poisoning the bucket
                v = np.nan_to_num(v, nan=0.0)
            out[f"{c}_tw"] = np.where(wsum > 0, np.bincount(bk, weights=w * v, minlength=nb) / wsum, np.nan)
    out["sec_nontrading"] = np.bincount(bk, weights=np.where(nt_iv, dur, 0.0), minlength=nb) / NS_PER_S

    # ---- end-of-bucket: last valid F_LAST record in the bucket
    rec_valid = good & ~in_intervals(lt, nts, nte) & (lt >= start) & (lt < end)
    eo = {c: np.full(nb, np.nan) for c in ["spread_ticks", "depth_L1", "depth_L5", "depth_L10", "mid"]}
    if rec_valid.any():
        vb = ((lt[rec_valid] - t0) // size - lo).astype(np.int64)
        # last index per bucket (records sorted by time)
        last_pos = pd.Series(np.flatnonzero(rec_valid)).groupby(vb).last()
        for c in eo:
            eo[c][last_pos.index.to_numpy()] = x[c][last_pos.to_numpy()]

    # ---- counts over all records in window
    win = (ts_all >= start) & (ts_all < end)
    ab = ((ts_all[win] - t0) // size - lo).astype(np.int64)
    out["n_updates"] = np.bincount(ab, minlength=nb)
    lw = is_last & win
    cb = ((lt[crossed & (lt >= start) & (lt < end)] - t0) // size - lo).astype(np.int64)
    out["n_crossed"] = np.bincount(cb, minlength=nb)
    flags = rec["flags"].to_numpy(np.int64)[win]
    out["n_bad_ts_recv"] = np.bincount(ab, weights=(flags & C.F_BAD_TS_RECV) != 0, minlength=nb).astype(np.int64)
    out["n_maybe_bad_book"] = np.bincount(ab, weights=(flags & C.F_MAYBE_BAD_BOOK) != 0, minlength=nb).astype(np.int64)
    lat = (ts_all[win] - rec["ts_event"].to_numpy(np.int64)[win]) / 1e3
    lat_med = np.full(nb, np.nan)
    lat_p99 = np.full(nb, np.nan)
    if win.any():
        g = pd.Series(lat).groupby(ab)
        q = g.quantile(0.5)
        lat_med[q.index.to_numpy()] = q.to_numpy()
        q = g.quantile(0.99)
        lat_p99[q.index.to_numpy()] = q.to_numpy()
    out["lat_med_us"], out["lat_p99_us"] = lat_med, lat_p99

    res = pd.DataFrame(out)
    for c, v in eo.items():
        res[f"{c}_eo"] = v

    if rv:
        lv, mv = lt[good & ~in_intervals(lt, nts, nte)], x["mid"][good & ~in_intervals(lt, nts, nte)]
        pts = t0 + grid[:, None] * size + np.arange(0, size // NS_PER_S + 1)[None, :] * NS_PER_S
        k = np.searchsorted(lv, pts.ravel(), side="left") - 1
        mid = np.where(k >= 0, mv[np.clip(k, 0, None)] if len(mv) else np.nan, np.nan).reshape(pts.shape)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.diff(np.log(mid), axis=1)
        cnt = np.isfinite(r).sum(axis=1)
        res["rv_1s"] = np.where(cnt > 0, np.nansum(r ** 2, axis=1), np.nan)
    return res


def mbp_minute(rec, t0, start, end, tick, nontrading) -> pd.DataFrame:
    f = book_features(rec, t0, start, end, NS_PER_MIN, tick, nontrading, rv=True)
    f = f.rename(columns={"rel": "min_rel", "spread_ticks_eo": "spread_ticks_eom", "mid_eo": "mid_eom",
                          "depth_L1_eo": "depth_L1_eom", "depth_L5_eo": "depth_L5_eom",
                          "depth_L10_eo": "depth_L10_eom"})
    cols = ["min_rel", "spread_ticks_eom", "spread_ticks_tw", "depth_L1_eom", "depth_L1_tw",
            "depth_L5_eom", "depth_L5_tw", "depth_L10_eom", "depth_L10_tw", "bid_depth_L5_tw",
            "ask_depth_L5_tw", "book_imb_L5_tw", "mid_eom", "rv_1s", "n_updates", "n_crossed",
            "sec_nontrading", "lat_med_us", "lat_p99_us", "n_bad_ts_recv", "n_maybe_bad_book"]
    return f[cols]


def mbp_second(rec, t0, start, end, tick, nontrading) -> pd.DataFrame:
    f = book_features(rec, t0, start, end, NS_PER_S, tick, nontrading, rv=False)
    f = f.rename(columns={"rel": "sec_rel", "mid_eo": "mid_eos"})
    f["nontrading_flag"] = f["sec_nontrading"] > 0
    return f[["sec_rel", "spread_ticks_tw", "depth_L1_tw", "depth_L5_tw", "mid_eos", "nontrading_flag"]]


def bbo_events(rec: pd.DataFrame) -> pd.DataFrame:
    """specs §5.4 / §10.1: F_LAST records' ts_recv, best bid/ask and their sizes
    (for the MBO as-of join, trade_cost_minute and mbo_second)."""
    m = (rec["flags"].to_numpy(np.int64) & C.F_LAST) != 0
    return pd.DataFrame({"ts_recv": rec["ts_recv"].to_numpy(np.int64)[m],
                         "bid_px_00": rec["bid_px"].to_numpy(float)[m],
                         "ask_px_00": rec["ask_px"].to_numpy(float)[m],
                         "bid_sz_00": rec["bid_d1"].to_numpy(float)[m],
                         "ask_sz_00": rec["ask_d1"].to_numpy(float)[m]})
