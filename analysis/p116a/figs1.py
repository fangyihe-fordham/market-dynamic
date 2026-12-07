"""ANALYSIS_PLAN 1.5 (latency), 1.7 (intraday seasonality on control days), 1.9 (v1.1 pilot preview).

    python -m p116a.figs1 --config analysis.yaml [--force]

Figures -> reports/figures/analysis/:
  latency_med.png, latency_p99.png   median across days of lat_med_us / lat_p99_us, [-5, +5] min,
                                     event days (34) vs control days (pooled), per role, log scale
  latency_box_t0.png                 distribution over 34 events at min_rel 0: event day vs the
                                     event's control-day mean, per role
  season_<var>.png                   control days, mean by clock minute 12:30-15:29, auction-1pm days
                                     vs other days (var = depth_L1_tw, spread_ticks_tw, n_updates, n_trades)
  v11_preview_{slope,es_vw,cancel_int}.png   pilot 2026-09-16 event day only, ES and ZN
Tables -> reports/tables/: latency_t0, season_checks
Seasonality uses the raw feature tables (treasury depth NOT cut at +50, so 15:00 is visible).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import (CTRL_C, EVENT_C, INK, MUTED, SURFACE, fig_path, load_cfg, load_table, parser, run_stage,
                     style, write_table)

LAT_WIN = (-5, 5)
SEASON_VARS = [("depth_L1_tw", "L1 depth (contracts)"), ("spread_ticks_tw", "Spread (ticks)"),
               ("n_updates", "MBP-10 updates per minute"), ("n_trades", "Trades per minute")]


def clock_ticks(ax):
    ticks = [-90, -60, -30, 0, 30, 60, 89]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["12:30", "13:00", "13:30", "14:00", "14:30", "15:00", "15:29"], fontsize=7)


def grid(roles, title, ylabel):
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.5), facecolor=SURFACE, sharex=True)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.supylabel(ylabel, color=MUTED, fontsize=9)
    return fig, dict(zip(roles, axes.flat))


def latency(cfg, p: pd.DataFrame, outs: dict) -> None:
    roles = cfg["roles"]
    w = p[p.min_rel.between(*LAT_WIN)]
    for var, name in (("lat_med_us", "latency_med"), ("lat_p99_us", "latency_p99")):
        fig, ax_of = grid(roles, f"ts_recv - ts_event, {var} (median across days); event days n=34 vs control days pooled",
                          "Microseconds (log scale)")
        for role, ax in ax_of.items():
            style(ax, presser=False)
            r = w[w.role == role]
            for dt, c, lab in (("event", EVENT_C, "Event day"), ("control", CTRL_C, "Control days")):
                s = r[r.day_type == dt].groupby("min_rel")[var].median()
                ax.plot(s.index, s.values, color=c, linewidth=2, marker="o", markersize=3, label=lab)
            ax.set_yscale("log")
            ax.set_title(role, color=INK, fontsize=9, loc="left")
        ax_of[roles[0]].legend(frameon=False, fontsize=8)
        fig.supxlabel("Minutes relative to 14:00 ET", color=INK, fontsize=9)
        fig.tight_layout()
        fig.savefig(outs[name], dpi=120, facecolor=SURFACE)
        plt.close(fig)

    t0 = p[p.min_rel == 0]
    ev = t0[t0.day_type == "event"].set_index(["event_id", "role"]).lat_med_us
    ct = t0[t0.day_type == "control"].groupby(["event_id", "role"]).lat_med_us.mean()
    both = pd.concat({"event": ev, "control": ct}, axis=1).reset_index()
    fig, ax = plt.subplots(figsize=(12, 4.5), facecolor=SURFACE)
    style(ax, t0=False, presser=False)
    pos = np.arange(len(roles))
    for off, col, c in ((-0.18, "control", CTRL_C), (0.18, "event", EVENT_C)):
        data = [both.loc[both.role == r, col].dropna().to_numpy() for r in roles]
        bp = ax.boxplot(data, positions=pos + off, widths=0.32, patch_artist=True, showfliers=True,
                        medianprops={"color": INK}, flierprops={"markersize": 3, "markeredgecolor": c})
        for b in bp["boxes"]:
            b.set(facecolor=c, edgecolor=c, alpha=0.75)
    ax.set_xticks(pos)
    ax.set_xticklabels(roles, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("lat_med_us at 14:00-14:01 (log)", color=INK, fontsize=9)
    ax.set_title("Median feed latency in the statement minute: 34 events, event day (blue) vs mean of its control days (orange)",
                 color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(outs["latency_box_t0"], dpi=120, facecolor=SURFACE)
    plt.close(fig)

    tab = both.groupby("role").agg(event_median=("event", "median"), control_median=("control", "median"))
    ratio = (both.event / both.control).groupby(both.role)
    tab["ratio_median"] = ratio.median()
    tab["share_events_ratio_gt_2"] = ratio.apply(lambda x: (x > 2).mean())
    p99 = t0.groupby(["role", "day_type"]).lat_p99_us.median().unstack()
    tab["p99_event_median"] = p99["event"]
    tab["p99_control_median"] = p99["control"]
    write_table(cfg, tab.reindex(roles).reset_index(), "latency_t0", floatfmt=".3g")


def seasonality(cfg, outs: dict) -> None:
    roles = cfg["roles"]
    pan = pd.read_parquet(cfg["_out_dir"] / "panel_minute.parquet",
                          columns=["event_id", "role", "date", "day_type", "sample", "auction_1pm"])
    days = pan[(pan["sample"] == "main") & (pan.day_type == "control")].drop_duplicates(["event_id", "role", "date"])
    cols = ["date", "event_id", "role", "day_type", "min_rel"]
    raw = load_table(cfg, "mbp_minute", columns=cols + ["depth_L1_tw", "spread_ticks_tw", "n_updates"])
    tr = load_table(cfg, "trades_minute", columns=cols + ["n_trades"])
    raw = raw.merge(tr, on=cols, how="left").merge(days[["event_id", "role", "date", "auction_1pm"]],
                                                   on=["event_id", "role", "date"])
    # a control date can serve several events: count each (date, role) once
    raw = raw.drop_duplicates(["date", "role", "min_rel"])
    for var, label in SEASON_VARS:
        fig, ax_of = grid(roles, f"Control days, mean by clock minute: {label}; days with a 13:00 Note/Bond auction vs others",
                          label)
        for role, ax in ax_of.items():
            style(ax, t0=False, presser=False)
            for x in (-60, 60):
                ax.axvline(x, color=MUTED, linewidth=0.6, linestyle=":")
            r = raw[raw.role == role]
            for a, c, lab in ((0, EVENT_C, "No 13:00 auction"), (1, CTRL_C, "13:00 coupon auction")):
                s = r[r.auction_1pm == a].groupby("min_rel")[var].mean()
                n = r[r.auction_1pm == a].date.nunique()
                ax.plot(s.index, s.values, color=c, linewidth=1.4, label=f"{lab} (n={n})")
            if var == "depth_L1_tw" and role in cfg["zq_roles"]:
                ax.set_yscale("log")
            ax.set_title(role, color=INK, fontsize=9, loc="left")
            ax.legend(frameon=False, fontsize=6.5, loc="best")
            clock_ticks(ax)
        fig.supxlabel("Clock time ET (dotted: 13:00 auction results, 15:00 treasury settlement)", color=INK, fontsize=9)
        fig.tight_layout()
        fig.savefig(outs[f"season_{var}"], dpi=120, facecolor=SURFACE)
        plt.close(fig)

    def ratio(r, var, a, b):
        x = r[r.min_rel.between(*a)][var].mean()
        y = r[r.min_rel.between(*b)][var].mean()
        return x / y if y else np.nan

    rows = []
    for role in roles:
        r = raw[raw.role == role]
        row = {"role": role}
        for a, tag in ((1, "auction"), (0, "noauction")):
            ra = r[r.auction_1pm == a]
            row[f"upd_13_{tag}"] = ratio(ra, "n_updates", (-61, -59), (-75, -66))
            row[f"depth_13_{tag}"] = ratio(ra, "depth_L1_tw", (-61, -59), (-75, -66))
        row["depth_1500_vs_1440"] = ratio(r, "depth_L1_tw", (58, 62), (40, 50))
        row["upd_1500_vs_1440"] = ratio(r, "n_updates", (58, 62), (40, 50))
        rows.append(row)
    write_table(cfg, pd.DataFrame(rows), "season_checks", floatfmt=".3f")


def v11_preview(cfg, outs: dict) -> None:
    d = cfg["_features_dir"] / "v11_pilot"  # copied from data/scratch/v11_pilot (gitignored)
    be = pd.read_parquet(d / "book_ext_minute_main.parquet")
    tc = pd.read_parquet(d / "trade_cost_minute_main.parquet")
    ms = pd.read_parquet(d / "mbo_second_main.parquet")
    note = "pilot 2026-09-16, event day only, no control days"
    specs = [("v11_preview_slope", be, "min_rel", [("slope_bid_tw", "Bid", EVENT_C), ("slope_ask_tw", "Ask", CTRL_C)],
              "Book slope (contracts per tick, time-weighted)", False),
             ("v11_preview_es_vw", tc, "min_rel", [("es_vw", "Effective spread", EVENT_C)],
              "Effective spread (ticks, volume-weighted)", False),
             ("v11_preview_cancel_int", ms, "sec_rel", [("cancel_int", "Cancel intensity", EVENT_C)],
              "Cancels at best / L1 depth at second start", True)]
    for name, df, k, series, ylabel, log_es in specs:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE)
        for ax, role in zip(axes, ("ES", "ZN")):
            style(ax, presser=(k == "min_rel"))
            r = df[(df.role == role) & df[k].between(-60, 60)].sort_values(k)
            for col, lab, c in series:
                ax.plot(r[k], r[col], color=c, linewidth=1.6 if k == "min_rel" else 1.0, label=lab)
            if log_es and role == "ES":
                ax.set_yscale("log")  # #32: ES/NQ cancel_int in logs
            ax.set_title(f"{role}{' (log scale)' if log_es and role == 'ES' else ''}", color=INK, fontsize=9, loc="left")
            ax.set_xlabel(f"{'Minutes' if k == 'min_rel' else 'Seconds'} relative to 14:00 ET", color=INK, fontsize=8)
            if len(series) > 1:
                ax.legend(frameon=False, fontsize=8)
        axes[0].set_ylabel(ylabel, color=INK, fontsize=9)
        fig.suptitle(f"v1.1 preview: {ylabel} ({note})", color=INK, fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(outs[name], dpi=120, facecolor=SURFACE)
        plt.close(fig)


def main() -> None:
    args = parser(__doc__).parse_args()
    cfg = load_cfg(args.config)
    names = (["latency_med", "latency_p99", "latency_box_t0"] + [f"season_{v}" for v, _ in SEASON_VARS]
             + ["v11_preview_slope", "v11_preview_es_vw", "v11_preview_cancel_int"])
    outs = {n: fig_path(cfg, n) for n in names}
    inputs = [cfg["_out_dir"] / "panel_minute.parquet", cfg["_features_dir"] / "mbp_minute",
              cfg["_features_dir"] / "trades_minute", cfg["_features_dir"] / "v11_pilot"]

    def fn():
        p = pd.read_parquet(inputs[0])
        latency(cfg, p[p["sample"] == "main"], outs)
        seasonality(cfg, outs)
        v11_preview(cfg, outs)
        return {"figures": len(outs)}

    run_stage(cfg, "figs1", {"lat_win": LAT_WIN}, inputs,
              list(outs.values()) + [cfg["_table_dir"] / "latency_t0.csv", cfg["_table_dir"] / "season_checks.csv"],
              fn, args.force)


if __name__ == "__main__":
    main()
