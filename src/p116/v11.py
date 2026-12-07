"""v1.1 tables (specs §10) computed from raw DBN files, in two modes:

  main  input = the full download window [t0-90min, t0+90min); book_ext / trade_cost cover
        min_rel -90..89, data_end = t0+90min.
  bf    input truncated to the §10.5 backfill windows (mbp-10 [t0-35min, t0+31min),
        trades [t0-30min, t0+30min), mbo [t0-90s, t0+60s)); book_ext / trade_cost cover
        min_rel -30..29, data_end = t0+31min.
mbo_second always covers sec_rel -60..59. Every table carries `src` = mode.

Instruments come from the saved `definitions` part of the date (instrument_id as seen in the
data, plus the tick); non-trading intervals from the saved `nontrading_intervals` part.
Status and definition are never re-downloaded (§10.5).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .common import NS_PER_MIN, NS_PER_S, load_config, mbo_roles, meta, rpath, to_date, window_ns
from .features.book_ext import BookExtReducer, _px, levels_from_ndarray
from .features.mbo_second import mbo_second
from .features.trade_cost import trade_cost_minute, trade_cost_trades

TABLES = ["mbo_second", "book_ext_minute", "trade_cost_minute"]
BF_WIN_S = {"mbp-10": (-35 * 60, 31 * 60), "trades": (-30 * 60, 30 * 60), "mbo": (-90, 60)}
BF_OUT_MIN = (-30, 30)
SEC_OUT = (-60, 60)
KEYS = ["date", "day_type", "event_id", "role", "raw_symbol", "instrument_id"]
CHUNK = 1_000_000


def bf_windows(d, event_clock: str = "14:00:00", tz: str = "America/New_York") -> dict:
    """§10.5 windows, endpoints built in America/New_York, then converted to UTC ns."""
    d = to_date(d)
    h, m, s = (int(x) for x in event_clock.split(":"))
    t0_local = dt.datetime(d.year, d.month, d.day, h, m, s)
    out = {}
    for schema, (a, b) in BF_WIN_S.items():
        ends = []
        for off in (a, b):
            loc = (t0_local + dt.timedelta(seconds=off)).replace(tzinfo=ZoneInfo(tz))
            ends.append(int(loc.timestamp()) * NS_PER_S)
        out[schema] = tuple(ends)
    return out


# ---------------------------------------------------------------- context
def day_context(cfg: dict, d) -> dict:
    d = to_date(d)
    y = d.year
    feat = rpath(cfg, "data/features")
    defs = pd.read_parquet(feat / "definitions" / f"year={y}" / f"part-{d}_definition.parquet")
    ntp = feat / "nontrading_intervals" / f"year={y}" / f"part-{d}_status.parquet"
    nt = pd.read_parquet(ntp) if ntp.exists() else pd.DataFrame(columns=["instrument_id", "start_ns", "end_ns"])
    jobs = pd.read_parquet(meta(cfg, "jobs.parquet"))
    j = jobs[jobs.date == d]
    km = defs[KEYS].drop_duplicates()
    iid = {r.raw_symbol: int(r.instrument_id) for r in defs.drop_duplicates("raw_symbol").itertuples()}
    tick = {int(r.instrument_id): float(r.min_price_increment) for r in defs.drop_duplicates("instrument_id").itertuples()}
    nts = {}
    for i, g in nt.drop_duplicates(["instrument_id", "start_ns", "end_ns"]).groupby("instrument_id"):
        nts[int(i)] = list(zip(g.start_ns.astype(np.int64), g.end_ns.astype(np.int64)))
    mbo_syms = set(j[j.schema == "mbo"].raw_symbol)
    t0, ws, we = window_ns(cfg, d)
    return {"date": d, "t0": t0, "ws": ws, "we": we, "km": km, "iids": sorted(set(iid.values())),
            "mbo_iids": sorted(iid[s] for s in mbo_syms if s in iid), "tick": tick, "nt": nts}


def keep_files(cfg: dict, d) -> dict:
    k = rpath(cfg, cfg["storage"]["scratch_dir"]) / "keep"
    return {"mbp-10": sorted(k.glob(f"{d}_mbp-10*.dbn.zst")), "trades": sorted(k.glob(f"{d}_trades*.dbn.zst")),
            "mbo": sorted(k.glob(f"{d}_mbo*.dbn.zst"))}


def _nd(paths, count=CHUNK):
    import databento as db
    for p in paths:
        for a in db.DBNStore.from_file(p).to_ndarray(count=count):
            yield a


def _sel(a, lo, hi):
    ts = a["ts_recv"].astype(np.int64)
    return a[(ts >= lo) & (ts < hi)]


# ---------------------------------------------------------------- per schema
def run_mbp(paths, ctx, in_win, out_win) -> dict:
    """-> {iid: BookExtReducer} after streaming the MBP-10 file(s)."""
    t0 = ctx["t0"]
    red = {i: BookExtReducer(t0, *out_win, ctx["tick"].get(i, np.nan), ctx["nt"].get(i, []), SEC_OUT)
           for i in ctx["iids"]}
    for a in _nd(paths):
        a = _sel(a, *in_win)
        if not len(a):
            continue
        ids = a["instrument_id"].astype(np.int64)
        for i in np.unique(ids):
            if int(i) in red:
                red[int(i)].update(levels_from_ndarray(a[ids == i]))
    return red


def read_trades(paths, in_win) -> pd.DataFrame:
    parts = []
    for a in _nd(paths):
        a = _sel(a, *in_win)
        parts.append(pd.DataFrame({"ts_recv": a["ts_recv"].astype(np.int64), "price": _px(a, "price"),
                                   "size": a["size"].astype(float), "side": a["side"].astype(str),
                                   "instrument_id": a["instrument_id"].astype(np.int64)}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["ts_recv", "price", "size", "side", "instrument_id"])


def read_mbo(paths, lo, hi) -> pd.DataFrame:
    parts = []
    for a in _nd(paths, count=2_000_000):
        a = _sel(a, lo, hi)
        if len(a):
            parts.append(pd.DataFrame({"ts_recv": a["ts_recv"].astype(np.int64), "action": a["action"].astype(str),
                                       "side": a["side"].astype(str), "price": _px(a, "price"),
                                       "size": a["size"].astype(float),
                                       "instrument_id": a["instrument_id"].astype(np.int64)}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["ts_recv", "action", "side", "price", "size", "instrument_id"])


def _attach(feat: pd.DataFrame, km: pd.DataFrame, iid: int, src: str) -> pd.DataFrame:
    k = km[km.instrument_id == iid]
    return k.merge(feat.assign(instrument_id=iid), on="instrument_id").assign(src=src)


def compute_day(cfg: dict, d, files: dict, mode: str) -> dict:
    """Compute the three v1.1 tables for one date from raw files (see module docstring)."""
    ctx = day_context(cfg, d)
    t0, ws, we = ctx["t0"], ctx["ws"], ctx["we"]
    if mode == "main":
        win = {s: (ws, we) for s in BF_WIN_S}
        out_min = (ws, we)
    elif mode == "bf":
        win = bf_windows(d, cfg["event_clock"], cfg["tz"])
        out_min = (t0 + BF_OUT_MIN[0] * NS_PER_MIN, t0 + BF_OUT_MIN[1] * NS_PER_MIN)
    else:
        raise ValueError(mode)
    data_end = win["mbp-10"][1]
    sec_lo, sec_hi = t0 + SEC_OUT[0] * NS_PER_S, t0 + SEC_OUT[1] * NS_PER_S
    km = ctx["km"]

    red = run_mbp(files["mbp-10"], ctx, win["mbp-10"], out_min)
    tr = read_trades(files["trades"], win["trades"])
    mb = read_mbo(files["mbo"], max(win["mbo"][0], sec_lo), min(win["mbo"][1], sec_hi)) if files.get("mbo") else None

    be, tc, ms, per_trade, fvs = [], [], [], [], {}
    for i, r in red.items():
        f, bbo, nsec = r.result()
        fvs[i] = r.first_valid
        tick, nt = ctx["tick"].get(i, np.nan), ctx["nt"].get(i, [])
        be.append(_attach(f, km, i, mode))
        g = tr[tr.instrument_id == i]
        tc.append(_attach(trade_cost_minute(g, bbo, t0, *out_min, data_end, tick, nt), km, i, mode))
        if len(g):
            per_trade.append(trade_cost_trades(g, bbo, t0, data_end, tick, nt).assign(instrument_id=i))
        if mb is not None and i in ctx["mbo_iids"]:
            ms.append(_attach(mbo_second(mb[mb.instrument_id == i], bbo, nsec, t0, sec_lo, sec_hi, nt), km, i, mode))
    cat = lambda x: pd.concat(x, ignore_index=True) if x else pd.DataFrame()
    return {"book_ext_minute": cat(be), "trade_cost_minute": cat(tc), "mbo_second": cat(ms),
            "_first_valid": fvs, "_t0": t0, "_trades": cat(per_trade)}


if __name__ == "__main__":  # quick manual run on the pilot keep files
    import sys
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
    d = cfg["pilot"]["event_dates"][0]
    r = compute_day(cfg, d, keep_files(cfg, d), "main")
    for t in TABLES:
        print(t, r[t].shape)
