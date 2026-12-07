"""mbo_minute (specs §5.5), chunked.

- at_best: BBO strictly before the MBO record (merge_asof backward,
  allow_exact_matches=False) from MBP-10 F_LAST records.
- fleeting_share_X: among adds in the minute (added inside the window), share whose
  *first* subsequent event is Cancel or Modify with dt <= X. Fill as first event,
  or no further event inside the window, is not fleeting.
- cancel_lifetime_med_ms: median add->cancel time of cancels in the minute whose
  add is inside the window. Cancels of orders added before the window are counted
  in n_cancel and n_left_censored_cancel only.
- n_cancel_fillrel (diagnostic, not in spec): cancels that share order_id and
  ts_event with a Fill, i.e. likely book deletions caused by a full fill.
State across chunks: one DataFrame of window adds indexed by order_id.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import constants as C
from ..common import NS_PER_MIN
from .book import _grid

A, CX, M, F, T = C.ACTION_ADD, C.ACTION_CANCEL, C.ACTION_MODIFY, C.ACTION_FILL, C.ACTION_TRADE
BID, ASK = C.SIDE_BID, C.SIDE_ASK


class MBOAccumulator:
    def __init__(self, t0: int, start: int, end: int, thresholds_s):
        self.t0, self.start, self.end = t0, start, end
        self.grid = _grid(t0, start, end, NS_PER_MIN)
        self.th = {f"{int(round(x * 1000))}ms": int(round(x * 1e9)) for x in thresholds_s}
        self.parts: list[pd.DataFrame] = []
        self.adds = pd.DataFrame({"ts_add": pd.Series(dtype=np.int64), "min_add": pd.Series(dtype=np.int64),
                                  "next_action": pd.Series(dtype=object), "dt_next": pd.Series(dtype=float)})
        self.adds.index = pd.Index([], dtype=np.uint64, name="order_id")
        self.lifetimes: list[pd.DataFrame] = []
        self.prev_fills = pd.DataFrame(columns=["order_id", "ts_event"])

    def update(self, chunk: pd.DataFrame, bbo: pd.DataFrame) -> None:
        ts = chunk["ts_recv"].to_numpy().astype(np.int64)
        ch = chunk.loc[(ts >= self.start) & (ts < self.end)].copy()
        if ch.empty:
            return
        ch["ts_recv"] = ch["ts_recv"].astype(np.int64)
        ch["ts_event"] = ch["ts_event"].astype(np.int64) if "ts_event" in ch else ch["ts_recv"]
        ch["order_id"] = ch["order_id"].astype(np.uint64)
        ch["action"] = ch["action"].astype(str)
        ch["side"] = ch["side"].astype(str)
        ch["_seq"] = np.arange(len(ch))
        ch = ch.sort_values(["ts_recv", "_seq"], kind="stable")
        b = bbo[["ts_recv", "bid_px_00", "ask_px_00"]].astype({"ts_recv": np.int64}).sort_values("ts_recv")
        ch = pd.merge_asof(ch, b.rename(columns={"bid_px_00": "bb", "ask_px_00": "ba"}), on="ts_recv",
                           direction="backward", allow_exact_matches=False)
        ch["min_rel"] = (ch["ts_recv"] - self.t0) // NS_PER_MIN
        act, side = ch["action"], ch["side"]
        at_best = ((side == BID) & (ch["price"] >= ch["bb"])) | ((side == ASK) & (ch["price"] <= ch["ba"]))

        # fill-related cancels (same order_id & ts_event as a fill, incl. previous chunk tail)
        fills = pd.concat([self.prev_fills, ch.loc[act == F, ["order_id", "ts_event"]]], ignore_index=True)
        fkey = set(zip(fills["order_id"].astype(np.uint64), fills["ts_event"].astype(np.int64)))
        is_c = act == CX
        fillrel = pd.Series(False, index=ch.index)
        if fkey and is_c.any():
            fillrel[is_c] = [k in fkey for k in zip(ch.loc[is_c, "order_id"], ch.loc[is_c, "ts_event"])]
        last_te = ch["ts_event"].max()
        self.prev_fills = fills[fills["ts_event"].astype(np.int64) >= last_te]

        # ---- adds into state
        new = ch.loc[act == A, ["order_id", "ts_recv", "min_rel"]].drop_duplicates("order_id", keep="last")
        new = new.set_index("order_id").rename(columns={"ts_recv": "ts_add", "min_rel": "min_add"})
        new["next_action"], new["dt_next"] = None, np.nan
        self.adds = pd.concat([self.adds[~self.adds.index.isin(new.index)], new])

        # ---- first subsequent event
        ev = ch.loc[act.isin([CX, M, F]), ["order_id", "ts_recv", "action", "min_rel"]]
        pend = self.adds[self.adds["next_action"].isna()]
        j = ev[ev["order_id"].isin(pend.index)].join(pend[["ts_add"]], on="order_id")
        j = j[j["ts_recv"] >= j["ts_add"]]
        first = j.groupby("order_id", sort=False).first()
        if len(first):
            self.adds.loc[first.index, "next_action"] = first["action"].to_numpy()
            self.adds.loc[first.index, "dt_next"] = (first["ts_recv"] - first["ts_add"]).to_numpy(float)

        # ---- cancel lifetimes / left-censored
        cx = ch.loc[is_c, ["order_id", "ts_recv", "min_rel"]]
        cj = cx.join(self.adds[["ts_add"]], on="order_id")
        known = cj["ts_add"].notna() & (cj["ts_recv"] >= cj["ts_add"])
        if known.any():
            self.lifetimes.append(pd.DataFrame({"min_rel": cj.loc[known, "min_rel"].to_numpy(),
                                                "life_ns": (cj.loc[known, "ts_recv"] - cj.loc[known, "ts_add"]).to_numpy(float)}))
        left_c = pd.Series(False, index=ch.index)
        left_c[cj.index[~known]] = True

        # ---- per-minute counts
        sz = ch["size"].astype(float)
        ind = pd.DataFrame({"min_rel": ch["min_rel"]})
        for name, a in [("add", A), ("cancel", CX), ("modify", M), ("fill", F), ("trade", T)]:
            ind[f"n_{name}"] = act == a
        for name, a in [("add", A), ("cancel", CX), ("modify", M)]:
            ind[f"n_{name}_best"] = (act == a) & at_best
            ind[f"n_{name}_away"] = (act == a) & ~at_best
        for name, a in [("add", A), ("cancel", CX)]:
            ind[f"n_{name}_bid"] = (act == a) & (side == BID)
            ind[f"n_{name}_ask"] = (act == a) & (side == ASK)
        ind["qty_add"] = np.where(act == A, sz, 0.0)
        ind["qty_cancel"] = np.where(is_c, sz, 0.0)
        ind["n_left_censored_cancel"] = left_c
        ind["n_cancel_fillrel"] = fillrel
        self.parts.append(ind.groupby("min_rel").sum(numeric_only=True))

    def result(self) -> pd.DataFrame:
        out = pd.DataFrame(index=pd.Index(self.grid, name="min_rel"))
        if self.parts:
            tot = pd.concat(self.parts).groupby(level=0).sum()
            out = out.join(tot)
        cnt_cols = [c for c in out.columns]
        out = out.fillna(0)
        for c in cnt_cols:
            out[c] = out[c].astype(np.int64) if not c.startswith("qty") else out[c].astype(float)
        if not cnt_cols:
            for c in ["n_add", "n_cancel", "qty_add", "qty_cancel"]:
                out[c] = 0
        with np.errstate(invalid="ignore", divide="ignore"):
            out["cancel_add_ratio"] = np.where(out["n_add"] > 0, out["n_cancel"] / out["n_add"].where(out["n_add"] > 0, 1), np.nan)
            out["cancel_add_ratio_qty"] = np.where(out["qty_add"] > 0, out["qty_cancel"] / out["qty_add"].where(out["qty_add"] > 0, 1), np.nan)
        ad = self.adds
        g = ad.groupby("min_add")
        is_cm = ad["next_action"].isin([CX, M])
        for k, th in self.th.items():
            fl = (is_cm & (ad["dt_next"] <= th)).groupby(ad["min_add"]).mean()
            out[f"fleeting_share_{k}"] = fl.reindex(out.index).astype(float)
        if self.lifetimes:
            lt = pd.concat(self.lifetimes)
            out["cancel_lifetime_med_ms"] = (lt.groupby("min_rel")["life_ns"].median() / 1e6).reindex(out.index)
        else:
            out["cancel_lifetime_med_ms"] = np.nan
        return out.reset_index()
