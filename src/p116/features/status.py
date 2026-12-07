"""Status-derived tables (specs §5.0, §5.6).

State machine: each status record updates the carried `action` (ignored when the
record's action is NONE) and carried `is_trading` (ignored when NOT_AVAILABLE '~').
Non-trading <=> action != TRADING or is_trading == 'N'. If no status precedes the
window the initial state is unknown and treated as trading (reported in QA).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import constants as C


def _states(st: pd.DataFrame) -> pd.DataFrame:
    st = st.sort_values("ts_recv", kind="stable").reset_index(drop=True)
    act = st["action"].astype(int).where(st["action"].astype(int) != C.STATUSACTION_NONE)
    it = st["is_trading"].astype(str).where(st["is_trading"].astype(str) != C.TRISTATE_NOT_AVAILABLE)
    st = st.assign(state_action=act.ffill(), state_is_trading=it.ffill())
    st["nontrading"] = (st["state_action"].notna() & (st["state_action"] != C.STATUSACTION_TRADING)) | (
        st["state_is_trading"] == C.TRISTATE_NO)
    return st


def window_status(st: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """Records in [start, end) plus the last record before start."""
    st = st.sort_values("ts_recv", kind="stable")
    ts = st["ts_recv"].to_numpy(np.int64)
    before = st[ts < start].tail(1)
    return pd.concat([before, st[(ts >= start) & (ts < end)]], ignore_index=True)


def nontrading_intervals(st: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    cols = ["start_ns", "end_ns", "action"]
    if st is None or len(st) == 0:
        return pd.DataFrame(columns=cols)
    s = _states(st)
    ts = s["ts_recv"].to_numpy(np.int64)
    pre = s[ts < start].tail(1)
    init_nt = bool(pre["nontrading"].iloc[0]) if len(pre) else False
    init_act = pre["state_action"].iloc[0] if len(pre) else np.nan
    w = s[(ts >= start) & (ts < end)]
    times = [start] + w["ts_recv"].astype(np.int64).tolist()
    nts = [init_nt] + w["nontrading"].tolist()
    acts = [init_act] + w["state_action"].tolist()
    out, cur = [], None
    for t, n, a in zip(times, nts, acts):
        if n and cur is None:
            cur = [t, None, a]
        elif not n and cur is not None:
            cur[1] = t
            out.append(cur)
            cur = None
    if cur is not None:
        cur[1] = end
        out.append(cur)
    df = pd.DataFrame(out, columns=cols)
    return df.astype({"start_ns": np.int64, "end_ns": np.int64})


def velocity_logic(st: pd.DataFrame, start: int, end: int) -> dict:
    """Pre-Open entered from continuous Trading inside the window (CME Velocity Logic)."""
    if st is None or len(st) == 0:
        return {"n_vl_events": 0, "sec_vl": 0.0}
    s = _states(st)
    prev = s["state_action"].shift(1)
    ts = s["ts_recv"].to_numpy(np.int64)
    ev = (s["action"].astype(int) == C.STATUSACTION_PRE_OPEN) & (prev == C.STATUSACTION_TRADING) & (
        ts >= start) & (ts < end)
    n, sec = 0, 0.0
    for i in np.flatnonzero(ev.to_numpy()):
        n += 1
        after = s.iloc[i + 1:]
        back = after[after["state_action"] == C.STATUSACTION_TRADING]
        t_end = min(int(back["ts_recv"].iloc[0]), end) if len(back) else end
        sec += (t_end - int(ts[i])) / 1e9
    return {"n_vl_events": n, "sec_vl": sec}
