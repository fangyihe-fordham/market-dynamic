"""ANALYSIS_PLAN Phase 2: monetary-policy surprise and post-announcement returns.

    python -m p116a.surprise --config analysis.yaml [--refresh] [--force]

2.1 mp1 (Kuttner 2001) from ZQ event-day mid_eom (forward-filled), rate = 100 - price, in bp:
      r_pre = min_rel -11 (13:50), r_post = min_rel 19 (14:20)
      mp1 = D / (D - d) * (r_post - r_pre)      D = days in month, d = day of month
      D - d < 7 -> ZQ1 change, unscaled
    robustness: mp1_k3 (Kuttner's original "last 3 days" threshold), windows [-6, +14] and [-16, +24].
2.2 dsr3_0..3 = same-window rate change of SR3_0..3 (bp); pc1 = first principal component of
    (mp1, dsr3_0..3), standardised, sign so that corr(pc1, mp1) > 0, unit variance.
Gate B item 4: pc1_post = same 5 series over min_rel -1 -> 19 (from ~13:59:59, no overlap with the
    RQ2(a) OFI window [13:40, 14:00)); sign aligned with mp1. RQ2(a) main = pc1_post, robust = pc1, mp1.
    surprise_pc1_overlap: corr(pc1, pc1_post), share of the [13:50, 14:00) SR3_1 move in pc1.
2.3 decision_bp = change of the FOMC target upper bound (FRED DFEDTARU, public CSV, cached in
    data/input/fred_fed_target.csv) from the last day before the meeting to the first day after.
2.5 ES, ZN, SR3_1 mid returns over [0, +10] and [0, +30] minutes: from mid_eom at min_rel -1 to
    min_rel 9 / 29, in ticks and log bp; NaN when an endpoint was forward-filled.

Outputs: data/analysis/surprise.parquet; tables surprise, surprise_post_ret, surprise_pc1_loadings,
surprise_flags; figure mp1_timeseries.png.
"""
from __future__ import annotations

import calendar
import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import CTRL_C, EVENT_C, INK, MUTED, SURFACE, fig_path, load_cfg, load_table, parser, run_stage, style, write_table

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFEDTARU"
WINDOWS = {"": (-11, 19), "_w6_14": (-6, 14), "_w16_24": (-16, 24), "_post": (-1, 19)}
PRE = (-11, -1)  # [13:50, 14:00): overlap of the surprise window with the OFI window
RET_ROLES = ["ES", "ZN", "SR3_1"]
HORIZONS = {"10": 9, "30": 29}


# ---- pieces (unit-tested) -------------------------------------------------------------------------
def rate_change_bp(mid: pd.Series, pre: int, post: int) -> float:
    return float(-(mid.get(post, np.nan) - mid.get(pre, np.nan)) * 100)


def mp1_value(date: str, dz0: float, dz1: float, threshold: int) -> float:
    t = pd.Timestamp(date)
    D = calendar.monthrange(t.year, t.month)[1]
    left = D - t.day
    if left < threshold:
        return dz1
    return dz0 * D / left


def decision_bp(fred: pd.DataFrame, date: str) -> float:
    f = fred.dropna(subset=["upper"]).sort_values("date")
    before = f[f.date < date].upper
    after = f[f.date > date].upper
    if before.empty or after.empty:
        return np.nan
    return float((after.iloc[0] - before.iloc[-1]) * 100)


def post_returns(df: pd.DataFrame, tick: float, horizons: dict) -> dict:
    s = df.set_index("min_rel")
    out = {}
    m0, f0 = s.mid_eom.get(-1, np.nan), s.ffilled.get(-1, 1)
    for name, end in horizons.items():
        m1, f1 = s.mid_eom.get(end, np.nan), s.ffilled.get(end, 1)
        ok = (f0 == 0) and (f1 == 0)
        out[f"ret_{name}_ticks"] = (m1 - m0) / tick if ok else np.nan
        out[f"ret_{name}_bp"] = float(np.log(m1 / m0) * 1e4) if ok else np.nan
    return out


def first_pc(x: pd.DataFrame, align=None) -> tuple[np.ndarray, pd.Series]:
    """First principal component of the standardised columns, unit variance, sign so that it
    correlates positively with `align` (default: the first column)."""
    z = (x - x.mean()) / x.std(ddof=1)
    _, _, vt = np.linalg.svd(z.to_numpy(), full_matrices=False)
    load = pd.Series(vt[0], index=x.columns)
    pc = z.to_numpy() @ vt[0]
    ref = x.iloc[:, 0] if align is None else align
    if np.corrcoef(pc, np.asarray(ref, dtype=float))[0, 1] < 0:
        pc, load = -pc, -load
    return pc / pc.std(ddof=1), load


def overlap_share(pc, full, pre) -> dict:
    """How much of a surprise measured from 13:50 is the [13:50, 14:00) move.
    cov_share_pre = cov(pre, full) / var(full) (additive split of var(full) into pre and post parts);
    r2_pc_on_pre = R^2 of pc on the pre-window move."""
    pc, full, pre = (np.asarray(v, dtype=float) for v in (pc, full, pre))
    return {"cov_share_pre": float(np.cov(pre, full)[0, 1] / np.var(full, ddof=1)),
            "r2_pc_on_pre": float(np.corrcoef(pc, pre)[0, 1] ** 2)}


# ---- assembly ---------------------------------------------------------------------------------------
def load_fred(cfg, refresh: bool) -> pd.DataFrame:
    path = cfg["_root"] / "data/input/fred_fed_target.csv"
    if refresh or not path.exists():
        with urllib.request.urlopen(FRED_URL, timeout=60) as r:
            path.write_bytes(r.read())
        print(f"downloaded {path}")
    f = pd.read_csv(path)
    f.columns = ["date", "upper"]
    f["upper"] = pd.to_numeric(f.upper, errors="coerce")
    return f


def build(cfg, fred: pd.DataFrame):
    p = pd.read_parquet(cfg["_out_dir"] / "panel_minute.parquet",
                        columns=["event_id", "role", "day_type", "date", "instrument_id", "sample", "min_rel",
                                 "mid_eom", "ffilled"])
    ev = p[p.day_type == "event"]
    meta_ev = pd.read_parquet(cfg["_meta_dir"] / "events.parquet")[["event_id", "has_sep"]]
    defs = load_table(cfg, "definitions", columns=["date", "instrument_id", "min_price_increment"])
    tick = defs.drop_duplicates(["date", "instrument_id"]).set_index(["date", "instrument_id"]).min_price_increment

    rows, rets = [], []
    for (eid, date, smp), g in ev.groupby(["event_id", "date", "sample"]):
        mids = {r: gg.set_index("min_rel").mid_eom for r, gg in g.groupby("role")}
        r = {"event_id": eid, "date": date, "sample": smp, "decision_bp": decision_bp(fred, date)}
        for suf, (a, b) in WINDOWS.items():
            dz = {k: rate_change_bp(mids[k], a, b) if k in mids else np.nan for k in ("ZQ0", "ZQ1")}
            r[f"dzq0{suf}"], r[f"dzq1{suf}"] = dz["ZQ0"], dz["ZQ1"]
            r[f"mp1{suf}"] = mp1_value(date, dz["ZQ0"], dz["ZQ1"], 7)
            for k in range(4):
                role = f"SR3_{k}"
                r[f"dsr3_{k}{suf}"] = rate_change_bp(mids[role], a, b) if role in mids else np.nan
        r["dsr3_1_pre"] = rate_change_bp(mids["SR3_1"], *PRE) if "SR3_1" in mids else np.nan
        r["mp1_k3"] = mp1_value(date, r["dzq0"], r["dzq1"], 3)
        t = pd.Timestamp(date)
        D = calendar.monthrange(t.year, t.month)[1]
        r["days_left"] = D - t.day
        r["mp1_src"] = "ZQ1" if D - t.day < 7 else "ZQ0 scaled"
        r["zq_ffilled_endpoint"] = int(g[(g.role.isin(["ZQ0", "ZQ1"])) & g.min_rel.isin(WINDOWS[""])].ffilled.sum())
        rows.append(r)
        for role in RET_ROLES:
            gg = g[g.role == role]
            if gg.empty:
                continue
            tk = tick.get((date, int(gg.instrument_id.iloc[0])), np.nan)
            rets.append({"event_id": eid, "date": date, "sample": smp, "role": role, "tick": tk,
                         **post_returns(gg[["min_rel", "mid_eom", "ffilled"]], tk, HORIZONS)})
    s = pd.DataFrame(rows).merge(meta_ev, on="event_id", how="left")
    main = s["sample"] == "main"
    cols = ["mp1", "dsr3_0", "dsr3_1", "dsr3_2", "dsr3_3"]
    sm = s.loc[main]
    pc, load = first_pc(sm[cols])
    pcp, loadp = first_pc(sm[[f"{c}_post" for c in cols]], align=sm.mp1)
    s.loc[main, "pc1"] = pc
    s.loc[main, "pc1_post"] = pcp
    loads = pd.DataFrame({"series": cols, "pc1": load.to_numpy(), "pc1_post": loadp.to_numpy()})
    ov = overlap_share(pc, sm.dsr3_1, sm.dsr3_1_pre)
    ov = {"corr_pc1_pc1_post": float(np.corrcoef(pc, pcp)[0, 1]), **ov,
          "corr_mp1_mp1_post": float(np.corrcoef(sm.mp1, sm.mp1_post)[0, 1])}
    return s, pd.DataFrame(rets), loads, ov


def flags(s: pd.DataFrame) -> pd.DataFrame:
    m = s[s["sample"] == "main"].copy()
    big = m.mp1.abs() > 25
    opp = (np.sign(m.mp1) * np.sign(m.decision_bp) < 0) & (m.mp1.abs() >= 2)
    m["flag"] = np.where(big, "|mp1|>25bp", np.where(opp, "sign opposite to decision", ""))
    return m.loc[m.flag != "", ["event_id", "date", "decision_bp", "mp1", "mp1_src", "dzq0", "dzq1", "flag"]]


def plot(cfg, s: pd.DataFrame, path) -> None:
    m = s[s["sample"] == "main"].sort_values("date")
    fig, ax = plt.subplots(figsize=(12, 4.2), facecolor=SURFACE)
    style(ax, t0=False, presser=False)
    x = np.arange(len(m))
    ax.bar(x, m.mp1, color=EVENT_C, width=0.7, label="mp1 surprise (bp)")
    ax.scatter(x, m.decision_bp / 5, color=CTRL_C, s=22, zorder=3, label="Decision / 5 (bp)")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([d[2:7] for d in m.date], rotation=90, fontsize=7)
    ax.set_ylabel("Basis points", color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Kuttner mp1 surprise per FOMC statement (13:50-14:20 ET), with the target change scaled by 1/5",
                 color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    fred = load_fred(cfg, args.refresh)
    out = cfg["_out_dir"] / "surprise.parquet"
    fp = fig_path(cfg, "mp1_timeseries")
    inputs = [cfg["_out_dir"] / "panel_minute.parquet", cfg["_root"] / "data/input/fred_fed_target.csv",
              cfg["_features_dir"] / "definitions"]

    def fn():
        s, rets, load, ov = build(cfg, fred)
        s.to_parquet(out, index=False)
        lead = ["event_id", "date", "sample", "has_sep", "decision_bp", "mp1", "mp1_src", "days_left", "dzq0",
                "dzq1", "mp1_k3", "mp1_w6_14", "mp1_w16_24", "dsr3_0", "dsr3_1", "dsr3_2", "dsr3_3", "pc1", "pc1_post", "mp1_post", "dsr3_1_pre",
                "zq_ffilled_endpoint"]
        write_table(cfg, s[lead].sort_values("date"), "surprise", floatfmt=".2f")
        write_table(cfg, rets.sort_values(["role", "date"]), "surprise_post_ret", floatfmt=".2f")
        write_table(cfg, load, "surprise_pc1_loadings", floatfmt=".3f")
        write_table(cfg, pd.DataFrame([ov]), "surprise_pc1_overlap", floatfmt=".3f")
        fl = flags(s)
        write_table(cfg, fl, "surprise_flags", floatfmt=".2f")
        plot(cfg, s, fp)
        return {"events": len(s), "flags": len(fl)}

    run_stage(cfg, "surprise", {"windows": WINDOWS, "horizons": HORIZONS}, inputs,
              [out, fp, cfg["_table_dir"] / "surprise.csv"], fn, args.force)


if __name__ == "__main__":
    main()
