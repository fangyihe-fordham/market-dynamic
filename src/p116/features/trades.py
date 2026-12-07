"""trades_minute (specs §5.3). Aggressor side: Bid = buyer-initiated, Ask = seller-initiated.

Trades inside non-trading intervals are excluded from volumes/OFI/VWAP and counted
in n_trades_nontrading.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import constants as C
from ..common import NS_PER_MIN
from .book import _grid, _nt_arrays, in_intervals


def trades_minute(df: pd.DataFrame, t0: int, start: int, end: int, nontrading) -> pd.DataFrame:
    grid = _grid(t0, start, end, NS_PER_MIN)
    nb, lo = len(grid), grid[0]
    ts = df["ts_recv"].to_numpy().astype(np.int64)
    win = (ts >= start) & (ts < end)
    nts, nte = _nt_arrays(nontrading)
    nt = in_intervals(ts, nts, nte) & win
    keep = win & ~nt
    b = ((ts - t0) // NS_PER_MIN - lo).astype(np.int64)
    sz = df["size"].to_numpy(dtype=float)
    px = df["price"].to_numpy(dtype=float)
    side = df["side"].astype(str).to_numpy()

    def s(mask, w=None):
        m = keep & mask
        return np.bincount(b[m], weights=None if w is None else w[m], minlength=nb)

    allm = np.ones(len(ts), bool)
    out = pd.DataFrame({"min_rel": grid})
    out["vol_buy"] = s(side == C.SIDE_BID, sz)
    out["vol_sell"] = s(side == C.SIDE_ASK, sz)
    out["vol_side_none"] = s(side == C.SIDE_NONE, sz)
    out["n_trades"] = s(allm).astype(np.int64)
    out["n_trades_nontrading"] = np.bincount(b[nt], minlength=nb).astype(np.int64)
    den = out["vol_buy"] + out["vol_sell"]
    out["ofi_trade"] = np.where(den > 0, (out["vol_buy"] - out["vol_sell"]) / den.where(den > 0, 1), np.nan)
    vol = s(allm, sz)
    out["vwap"] = np.where(vol > 0, s(allm, sz * px) / np.where(vol > 0, vol, 1), np.nan)
    return out
