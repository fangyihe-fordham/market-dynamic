"""book_ext_minute (specs §10.3), BBO with size (§10.1) and per-second MBP-10 counts (§10.2 n_mbp10_all).

Streaming: `BookExtReducer.update()` takes chunks of ONE instrument's MBP-10 records in time order,
as a dict of arrays (`levels_from_ndarray`). Multi-level OFI is summed per minute on the fly,
carrying the previous F_LAST record across chunks. Everything else is kept as a compact series
per F_LAST record and aggregated in `result()`.

Conventions (specs §5.0 / §10.0, same as book.py):
- Only F_LAST records set book state. A state holds from its ts_recv until the next F_LAST record.
- Valid record: both best prices finite, ask > bid, and ts_recv not in a non-trading interval.
  A crossed/locked state is invalid.
- Unknown state (§10.5): before the first valid F_LAST record of the input. Those seconds are left
  out of all time weights and counted in `sec_unknown_state`.
- Empty level: price NaN (UNDEF_PRICE). For the slope, a level also needs size > 0.
- OFI pair (n-1, n) = adjacent F_LAST records. It is dropped if either record is invalid; at
  level m it is dropped if any of the four level-m prices is empty. It belongs to the minute of
  record n. Minutes with no pair have ofi_l* = 0 (see n_ofi_pairs).
- n_slope_invalid counts valid F_LAST records in the minute where either side has < 3 valid levels.
- *_eom = value of the last valid F_LAST record in the minute (which can be NaN for a slope).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from databento_dbn import FIXED_PRICE_SCALE, UNDEF_PRICE

from .. import constants as C
from ..common import NS_PER_MIN, NS_PER_S
from .book import _grid, _nt_arrays, in_intervals

NLEV = 10
OFI_LEVELS = 5
BBO_COLS = ["ts_recv", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]
COLS = (["min_rel", "l1_bid_sz_tw", "l1_ask_sz_tw", "qimb_l1_tw", "qimb_l1_eom"]
        + [f"ofi_l{m}" for m in range(1, OFI_LEVELS + 1)]
        + ["n_ofi_pairs", "slope_bid_tw", "slope_ask_tw", "slope_bid_eom", "slope_ask_eom",
           "n_slope_invalid", "sec_unknown_state"])


def _px(a, name) -> np.ndarray:
    x = a[name].astype(np.int64)
    out = x.astype(float)
    out[x == UNDEF_PRICE] = np.nan
    return out / FIXED_PRICE_SCALE  # same arithmetic as DBNStore.to_df(price_type="float")


def levels_from_ndarray(a: np.ndarray) -> dict:
    """MBP-10 structured ndarray -> dict of arrays (prices float with UNDEF -> NaN)."""
    return {"ts_recv": a["ts_recv"].astype(np.int64), "flags": a["flags"].astype(np.int64),
            "bid_px": np.column_stack([_px(a, c) for c in C.BID_PX]),
            "ask_px": np.column_stack([_px(a, c) for c in C.ASK_PX]),
            "bid_sz": np.column_stack([a[c].astype(float) for c in C.BID_SZ]),
            "ask_sz": np.column_stack([a[c].astype(float) for c in C.ASK_SZ])}


def slope_side(px: np.ndarray, sz: np.ndarray, mid: np.ndarray, side: str, tick: float):
    """Book slope (lots per tick) = sum(cum_k * dist_k) / sum(dist_k^2) over valid levels; NaN if < 3."""
    valid = np.isfinite(px) & (sz > 0)
    dist = (mid[:, None] - px) if side == "bid" else (px - mid[:, None])
    d = np.where(valid, dist / tick, 0.0)
    cum = np.cumsum(np.where(valid, sz, 0.0), axis=1)
    num, den = (cum * d).sum(axis=1), (d * d).sum(axis=1)
    nv = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((nv >= 3) & (den > 0), num / np.where(den > 0, den, 1.0), np.nan)


class BookExtReducer:
    def __init__(self, t0: int, out_start: int, out_end: int, tick: float, nontrading, sec_range=None):
        self.t0, self.start, self.end = t0, out_start, out_end
        self.grid = _grid(t0, out_start, out_end, NS_PER_MIN)
        self.lo, self.nb = self.grid[0], len(self.grid)
        self.nts, self.nte = _nt_arrays(nontrading)
        self.tick = float(tick) if tick and np.isfinite(tick) and tick > 0 else np.nan
        self.ofi = np.zeros((OFI_LEVELS, self.nb))
        self.npairs = np.zeros(self.nb, np.int64)
        self.prev: dict | None = None
        self.parts: dict[str, list] = {k: [] for k in ("ts", "good", "bpx", "apx", "bsz", "asz", "sb", "sa")}
        self.sec = sec_range  # (s0, s1) seconds rel. t0, end exclusive: count ALL records per second
        self.nsec = np.zeros(sec_range[1] - sec_range[0], np.int64) if sec_range else None

    def update(self, lv: dict) -> None:
        ts_all = lv["ts_recv"]
        if self.sec is not None and len(ts_all):
            s = (ts_all - self.t0) // NS_PER_S - self.sec[0]
            s = s[(s >= 0) & (s < len(self.nsec))]
            self.nsec += np.bincount(s, minlength=len(self.nsec))
        m = (lv["flags"] & C.F_LAST) != 0
        if not m.any():
            return
        ts = ts_all[m]
        last = self.prev["ts"][0] if self.prev is not None else np.iinfo(np.int64).min
        if (np.diff(ts) < 0).any() or ts[0] < last:
            raise ValueError("MBP-10 records must arrive in ts_recv order")
        bpx, apx, bsz, asz = lv["bid_px"][m], lv["ask_px"][m], lv["bid_sz"][m], lv["ask_sz"][m]
        b0, a0 = bpx[:, 0], apx[:, 0]
        good = np.isfinite(b0) & np.isfinite(a0) & (a0 > b0)
        valid = good & ~in_intervals(ts, self.nts, self.nte)
        mid = (a0 + b0) / 2
        sb = slope_side(bpx, bsz, mid, "bid", self.tick)
        sa = slope_side(apx, asz, mid, "ask", self.tick)

        # ---- OFI over adjacent F_LAST pairs (previous chunk's last record prepended)
        L = OFI_LEVELS
        cur = {"ts": ts, "valid": valid, "bpx": bpx[:, :L], "apx": apx[:, :L], "bsz": bsz[:, :L], "asz": asz[:, :L]}
        if self.prev is not None:
            cat = {k: np.concatenate([self.prev[k], v]) for k, v in cur.items()}
            n_idx = np.arange(1, len(cat["ts"]))
        else:
            cat = cur
            n_idx = np.arange(1, len(ts))
        if len(n_idx):
            p_idx = n_idx - 1
            tn = cat["ts"][n_idx]
            use = cat["valid"][n_idx] & cat["valid"][p_idx] & (tn >= self.start) & (tn < self.end)
            bk = ((tn - self.t0) // NS_PER_MIN - self.lo).astype(np.int64)
            self.npairs += np.bincount(bk[use], minlength=self.nb)
            for lvl in range(L):
                pbn, pbp = cat["bpx"][n_idx, lvl], cat["bpx"][p_idx, lvl]
                pan, pap = cat["apx"][n_idx, lvl], cat["apx"][p_idx, lvl]
                qbn, qbp = cat["bsz"][n_idx, lvl], cat["bsz"][p_idx, lvl]
                qan, qap = cat["asz"][n_idx, lvl], cat["asz"][p_idx, lvl]
                ok = use & np.isfinite(pbn) & np.isfinite(pbp) & np.isfinite(pan) & np.isfinite(pap)
                with np.errstate(invalid="ignore"):
                    e = ((pbn >= pbp) * qbn - (pbn <= pbp) * qbp - (pan <= pap) * qan + (pan >= pap) * qap)
                self.ofi[lvl] += np.bincount(bk[ok], weights=e[ok], minlength=self.nb)
        self.prev = {k: v[-1:] for k, v in cur.items()}

        # ---- compact per-record series
        for k, v in (("ts", ts), ("good", good), ("bpx", b0), ("apx", a0), ("bsz", bsz[:, 0].astype(np.float32)),
                     ("asz", asz[:, 0].astype(np.float32)), ("sb", sb.astype(np.float32)),
                     ("sa", sa.astype(np.float32))):
            self.parts[k].append(v)

    def _series(self) -> dict:
        if not self.parts["ts"]:
            return {"ts": np.empty(0, np.int64), "good": np.empty(0, bool), "bpx": np.empty(0), "apx": np.empty(0),
                    "bsz": np.empty(0, np.float32), "asz": np.empty(0, np.float32), "sb": np.empty(0, np.float32),
                    "sa": np.empty(0, np.float32)}
        return {k: np.concatenate(v) for k, v in self.parts.items()}

    def bbo(self) -> pd.DataFrame:
        s = self._series()
        return pd.DataFrame({"ts_recv": s["ts"], "bid_px_00": s["bpx"], "ask_px_00": s["apx"],
                             "bid_sz_00": s["bsz"].astype(float), "ask_sz_00": s["asz"].astype(float)})

    def n_sec(self) -> pd.Series | None:
        if self.nsec is None:
            return None
        return pd.Series(self.nsec, index=np.arange(self.sec[0], self.sec[1]), name="n_mbp10_all")

    def result(self):
        """-> (book_ext_minute frame, bbo frame with size, per-second record counts or None)."""
        s = self._series()
        ts, good = s["ts"], s["good"]
        t0, size, nb, lo = self.t0, NS_PER_MIN, self.nb, self.lo
        nts, nte = self.nts, self.nte
        valid_rec = good & ~in_intervals(ts, nts, nte)
        fv = int(ts[valid_rec][0]) if valid_rec.any() else None

        with np.errstate(invalid="ignore", divide="ignore"):
            tot = s["bsz"].astype(float) + s["asz"].astype(float)
            x = {"l1_bid_sz": s["bsz"].astype(float), "l1_ask_sz": s["asz"].astype(float),
                 "qimb_l1": np.where(tot > 0, (s["bsz"].astype(float) - s["asz"].astype(float)) / np.where(tot > 0, tot, 1), np.nan),
                 "slope_bid": s["sb"].astype(float), "slope_ask": s["sa"].astype(float)}

        # ---- time weights over elementary intervals [bp_i, bp_i+1)
        edges = t0 + np.append(self.grid, self.grid[-1] + 1) * size
        inside = lambda a: a[(a > self.start) & (a < self.end)]
        extra = [np.array([fv], np.int64)] if fv is not None else []
        bp = np.unique(np.concatenate([edges, inside(ts), inside(nts), inside(nte), *[inside(e) for e in extra]]))
        b0, dur = bp[:-1], np.diff(bp).astype(float)
        sidx = np.searchsorted(ts, b0, side="right") - 1
        nt_iv = in_intervals(b0, nts, nte)
        unknown = np.ones(len(b0), bool) if fv is None else (b0 < fv)
        valid_iv = (sidx >= 0) & ~nt_iv & ~unknown
        valid_iv[valid_iv] &= good[sidx[valid_iv]]
        bk = ((b0 - t0) // size - lo).astype(np.int64)
        si = np.where(valid_iv, sidx, 0)
        out = {"min_rel": self.grid}
        for c, v in x.items():
            val = v[si] if len(ts) else np.zeros(len(si))
            w = np.where(valid_iv & np.isfinite(val), dur, 0.0)
            ws = np.bincount(bk, weights=w, minlength=nb)
            num = np.bincount(bk, weights=w * np.nan_to_num(val), minlength=nb)
            out[f"{c}_tw"] = np.where(ws > 0, num / np.where(ws > 0, ws, 1), np.nan)
        out["sec_unknown_state"] = np.bincount(bk, weights=np.where(unknown, dur, 0.0), minlength=nb) / NS_PER_S

        # ---- end of minute: last valid F_LAST record in the minute
        in_win = valid_rec & (ts >= self.start) & (ts < self.end)
        eom = {c: np.full(nb, np.nan) for c in ("qimb_l1", "slope_bid", "slope_ask")}
        n_inv = np.zeros(nb, np.int64)
        if in_win.any():
            vb = ((ts[in_win] - t0) // size - lo).astype(np.int64)
            last = pd.Series(np.flatnonzero(in_win)).groupby(vb).last()
            for c in eom:
                eom[c][last.index.to_numpy()] = x[c][last.to_numpy()]
            bad = ~np.isfinite(x["slope_bid"][in_win]) | ~np.isfinite(x["slope_ask"][in_win])
            n_inv = np.bincount(vb[bad], minlength=nb)

        res = pd.DataFrame(out)
        res["qimb_l1_eom"] = eom["qimb_l1"]
        for m in range(OFI_LEVELS):
            res[f"ofi_l{m + 1}"] = self.ofi[m]
        res["n_ofi_pairs"] = self.npairs
        res["slope_bid_eom"], res["slope_ask_eom"] = eom["slope_bid"], eom["slope_ask"]
        res["n_slope_invalid"] = n_inv
        return res[COLS], self.bbo(), self.n_sec()

    @property
    def first_valid(self) -> int | None:
        s = self._series()
        v = s["good"] & ~in_intervals(s["ts"], self.nts, self.nte)
        return int(s["ts"][v][0]) if v.any() else None


def book_ext_minute(lv: dict, t0: int, out_start: int, out_end: int, tick: float, nontrading) -> pd.DataFrame:
    r = BookExtReducer(t0, out_start, out_end, tick, nontrading)
    r.update(lv)
    return r.result()[0]


def first_valid_ts(bbo: pd.DataFrame, nontrading) -> int | None:
    """First valid BBO record (both prices, ask > bid, not in a non-trading interval)."""
    if bbo is None or len(bbo) == 0:
        return None
    ts = bbo["ts_recv"].to_numpy(np.int64)
    b, a = bbo["bid_px_00"].to_numpy(float), bbo["ask_px_00"].to_numpy(float)
    nts, nte = _nt_arrays(nontrading)
    v = np.isfinite(b) & np.isfinite(a) & (a > b) & ~in_intervals(ts, nts, nte)
    return int(ts[v][0]) if v.any() else None
