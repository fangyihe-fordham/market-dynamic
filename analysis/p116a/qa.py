"""ANALYSIS_PLAN 1.3 (sample table), 1.4 (QA tables), 1.6 (spread distribution).

    python -m p116a.qa --config analysis.yaml [--force]

Tables -> reports/tables/ (csv + md):
  sample                 one row per event (34 main + 2017 appendix); mp1 filled in Phase 2
  qa_missing             missing share per table x column x role (main sample)
  qa_side_none           vol_side_none / total volume per role, event vs control
  qa_n_controls          (event, role) with fewer than 5 control days
  qa_nontrading          (event, role, day, minute) with sec_nontrading > 0
  excl_k_*               non-auction control days per (event, role) and events left at K >= 1/2/3
  spread_one_tick        share of control-day minutes with spread_ticks_tw at 1 tick, per role
Figure: spread_hist_control.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import CTRL_C, INK, MUTED, SURFACE, fig_path, load_cfg, load_table, parser, run_stage, style, write_table
from .panel import sample_events

ONE_TICK_TOL = 1e-6


def cycle_of(date: str, cycles: dict) -> str:
    for name, (a, b) in cycles.items():
        if a <= date <= b:
            return name
    return ""


def sample_table(cfg, panel: pd.DataFrame) -> pd.DataFrame:
    ev = sample_events(cfg)
    roles = cfg["roles"]
    days = panel.drop_duplicates(["event_id", "role", "control_rank"])
    rows = []
    for _, e in ev.iterrows():
        d = days[days.event_id == e.event_id]
        evd = d[d.day_type == "event"].set_index("role")
        ctl = d[d.day_type == "control"]
        ref = ctl[ctl.role == "ZN"].sort_values("control_rank").date.tolist()
        nt = panel[(panel.event_id == e.event_id) & (panel.day_type == "event") & (panel.nt_flag == 1)]
        r = {"event_id": e.event_id, "date": e.date, "sample": e["sample"], "has_sep": bool(e.has_sep),
             "presser": bool(e.has_presser), "controls_ZN": ";".join(ref),
             "n_controls_ZQ0": int((ctl.role == "ZQ0").sum()), "n_controls_ZQ1": int((ctl.role == "ZQ1").sum()),
             # excl control set (#40, Gate A K>=2): non-auction control days; non-ZQ roles share ZN's dates
             "k_excl_nonZQ": int(((ctl.role == "ZN") & (ctl.auction_1pm == 0)).sum()),
             "k_excl_ZQ0": int(((ctl.role == "ZQ0") & (ctl.auction_1pm == 0)).sum()),
             "nontrading_event_day": ";".join(sorted(nt.role.unique())) if len(nt) else "",
             "mp1": np.nan, "cycle": cycle_of(e.date, cfg["cycles"])}
        for role in roles:
            r[f"sym_{role}"] = evd.raw_symbol.get(role, "")
        rows.append(r)
    st = pd.DataFrame(rows)
    k = cfg["sample"]["min_controls_excl"]
    st["in_excl_nonZQ"] = st.k_excl_nonZQ >= k
    st["in_excl_ZQ"] = st.k_excl_ZQ0 >= k
    f = cfg["_out_dir"] / "surprise.parquet"
    if f.exists():  # Phase 2.4 backfill
        su = pd.read_parquet(f)[["event_id", "decision_bp", "mp1", "pc1", "pc1_post"]]
        st = st.drop(columns="mp1").merge(su, on="event_id", how="left")
        lead = ["event_id", "date", "sample", "has_sep", "presser", "decision_bp", "mp1", "pc1", "pc1_post", "cycle",
                "k_excl_nonZQ", "in_excl_nonZQ", "k_excl_ZQ0", "in_excl_ZQ"]
        st = st[lead + [c for c in st.columns if c not in lead]]
    return st


def missing_table(cfg, ev_ids) -> pd.DataFrame:
    out = []
    for t in ("mbp_minute", "mbo_minute", "trades_minute", "mbp_second"):
        df = load_table(cfg, t)
        df = df[df.event_id.isin(ev_ids)]
        skip = {"date", "day_type", "event_id", "role", "raw_symbol", "instrument_id", "min_rel", "sec_rel"}
        cols = [c for c in df.columns if c not in skip]
        m = df[cols].isna().groupby(df.role).mean().T
        m.insert(0, "table", t)
        out.append(m.reset_index(names="column"))
    res = pd.concat(out, ignore_index=True)
    return res[["table", "column"] + [r for r in cfg["roles"] if r in res.columns]]


def main() -> None:
    args = parser(__doc__).parse_args()
    cfg = load_cfg(args.config)
    out = cfg["_out_dir"]
    inputs = [out / "panel_minute.parquet", cfg["_features_dir"], out / "surprise.parquet"]
    names = ["sample", "excl_k_events", "qa_missing", "qa_side_none", "qa_n_controls", "qa_nontrading", "spread_one_tick"]
    outputs = [cfg["_table_dir"] / f"{n}.csv" for n in names] + [fig_path(cfg, "spread_hist_control")]

    def fn():
        p = pd.read_parquet(inputs[0])
        main_p = p[p["sample"] == "main"]
        st = sample_table(cfg, p)
        write_table(cfg, st, "sample")
        main_ids = st.loc[st["sample"] == "main", "event_id"]
        write_table(cfg, missing_table(cfg, main_ids), "qa_missing", floatfmt=".3f")

        sn = main_p.groupby(["role", "day_type"])[["vol_side_none", "volume"]].sum()
        sn = (sn.vol_side_none / sn.volume).unstack("day_type").reindex(cfg["roles"])
        write_table(cfg, sn.reset_index().rename(columns={"event": "share_event", "control": "share_control"}),
                    "qa_side_none", floatfmt=".4f")

        k = (main_p[main_p.day_type == "control"].drop_duplicates(["event_id", "role", "control_rank"])
             .groupby(["event_id", "role"]).size())
        full = pd.MultiIndex.from_product([main_ids, cfg["roles"]], names=["event_id", "role"])
        k = k.reindex(full, fill_value=0).rename("n_controls").reset_index()
        write_table(cfg, k[k.n_controls < 5], "qa_n_controls")

        # Gate A (#40): non-auction control days per (event, role), for the excl K threshold
        ctl_days = main_p[main_p.day_type == "control"].drop_duplicates(["event_id", "role", "control_rank"])
        kx = ctl_days[ctl_days.auction_1pm == 0].groupby(["event_id", "role"]).size()
        kx = kx.reindex(full, fill_value=0).rename("k_excl").reset_index()
        dist = kx.pivot_table(index="k_excl", columns="role", values="event_id", aggfunc="count", fill_value=0)
        write_table(cfg, dist.reindex(columns=cfg["roles"], fill_value=0).reset_index(), "excl_k_distribution")
        thr = pd.DataFrame({f"events_k_ge_{t}": kx[kx.k_excl >= t].groupby("role").size()
                            for t in (1, 2, 3)}).reindex(cfg["roles"]).fillna(0).astype(int)
        thr["median_k_excl"] = kx.groupby("role").k_excl.median()
        write_table(cfg, thr.reset_index(), "excl_k_events")
        write_table(cfg, kx, "excl_k_by_event")

        nt = main_p[main_p.nt_flag == 1][["event_id", "role", "day_type", "date", "min_rel", "sec_nontrading"]]
        write_table(cfg, nt, "qa_nontrading")

        ctl = main_p[main_p.day_type == "control"]
        s = ctl.dropna(subset=["spread_ticks_tw"])
        one = s.assign(one=(s.spread_ticks_tw - 1).abs() < ONE_TICK_TOL,
                       le105=s.spread_ticks_tw <= 1.05, le15=s.spread_ticks_tw < 1.5,
                       # share of time at 1 tick, exact when every wider state is 2 ticks
                       t1=1 - (s.spread_ticks_tw - 1).clip(0, 1))
        tab = one.groupby("role").agg(n_minutes=("one", "size"), share_eq_1=("one", "mean"),
                                      time_at_1tick=("t1", "mean"),
                                      share_le_1_05=("le105", "mean"), share_lt_1_5=("le15", "mean"),
                                      median=("spread_ticks_tw", "median"),
                                      p90=("spread_ticks_tw", lambda x: x.quantile(0.9))).reindex(cfg["roles"])
        tab["large_tick_80pct_exact"] = tab.share_eq_1 >= 0.8
        tab["large_tick_80pct_le_1_05"] = tab.share_le_1_05 >= 0.8
        write_table(cfg, tab.reset_index(), "spread_one_tick", floatfmt=".3f")

        fig, axes = plt.subplots(3, 4, figsize=(12, 8), facecolor=SURFACE)
        for ax, role in zip(axes.flat, cfg["roles"]):
            style(ax, t0=False, presser=False)
            v = s[s.role == role].spread_ticks_tw.clip(upper=4)
            ax.hist(v, bins=np.arange(0.95, 4.06, 0.1), color=CTRL_C)
            ax.set_title(f"{role}: {tab.loc[role, 'share_eq_1']:.0%} at 1 tick", color=INK, fontsize=9, loc="left")
            ax.set_yscale("log")
        fig.supxlabel("Spread, ticks (time-weighted per minute, control days, clipped at 4)", color=INK, fontsize=9)
        fig.supylabel("Minutes (log scale)", color=MUTED, fontsize=9)
        fig.tight_layout()
        fig.savefig(outputs[-1], dpi=120, facecolor=SURFACE)
        plt.close(fig)
        return {"events": int((st["sample"] == "main").sum())}

    run_stage(cfg, "qa", {"cycles": cfg["cycles"], "roles": cfg["roles"], "tol": ONE_TICK_TOL,
                          "k_excl": cfg["sample"]["min_controls_excl"]}, inputs, outputs,
              fn, args.force)


if __name__ == "__main__":
    main()
