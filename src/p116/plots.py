"""Event-time figures (PLAN 3.5 / 5.2).

    python -m p116.plots --config config.yaml --event 2026-09-16      # pilot: one event
    python -m p116.plots --config config.yaml --full                  # all events, bootstrap CI

Per role: depth_L1_tw, spread_ticks_tw, cancel_add_ratio (+ derived ratio excluding
fill-related cancels, Open issue #9) by min_rel (-90..89).
Event day vs mean of control days. Colours: categorical slots 1/2 of the default
validated palette (event = blue, controls = orange); grey reference lines at
t0 (14:00) and the press conference (14:30).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import base_parser, load_config, rpath, to_date

EVENT_C, CTRL_C = "#2a78d6", "#eb6834"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a65", "#e4e3df"
VARS = [("mbp_minute", "depth_L1_tw", "L1 depth (contracts, time-weighted)"),
        ("mbp_minute", "spread_ticks_tw", "Spread (ticks, time-weighted)"),
        ("mbo_minute", "cancel_add_ratio", "Cancel / add ratio"),
        # derived (PLAN Open issue #9): drop CME's fill-triggered Cancel records
        ("mbo_minute", "cancel_add_ratio_exfill", "Cancel / add, excl. fill-related")]


def derive(df: pd.DataFrame) -> pd.DataFrame:
    if {"n_cancel", "n_cancel_fillrel", "n_add"} <= set(df.columns):
        df = df.assign(cancel_add_ratio_exfill=(df.n_cancel - df.n_cancel_fillrel) / df.n_add.where(df.n_add > 0))
    return df


def log_depth(v: pd.Series, ratio: float = 20.0) -> bool:
    """Log y-axis when the peak dwarfs the typical level, so control days stay readable."""
    v = v[v > 0]
    return len(v) > 0 and v.max() / v.median() > ratio


def load_table(cfg, table) -> pd.DataFrame:
    p = rpath(cfg, f"data/features/{table}")
    files = sorted(p.rglob("*.parquet")) if p.exists() else []
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.axvline(0, color=MUTED, linewidth=0.8, linestyle="--")
    ax.axvline(30, color=MUTED, linewidth=0.6, linestyle=":")


def boot_ci(mat: np.ndarray, n=1000, seed=116):
    """Event-level bootstrap of the mean across rows (events). mat: events x minutes."""
    rng = np.random.default_rng(seed)
    k = mat.shape[0]
    idx = rng.integers(0, k, size=(n, k))
    means = np.nanmean(mat[idx], axis=1)
    return np.nanpercentile(means, 2.5, axis=0), np.nanpercentile(means, 97.5, axis=0)


def per_event_series(df, var):
    """Return (event_mat, control_mat) event x min_rel: control = mean of that event's controls."""
    ev = df[df.day_type == "event"].pivot_table(index="event_id", columns="min_rel", values=var)
    ct = df[df.day_type == "control"].groupby(["event_id", "min_rel"])[var].mean().unstack()
    ct = ct.reindex(index=ev.index, columns=ev.columns)
    return ev, ct


def plot(cfg, events: list[str] | None, outdir, title_suffix):
    outdir.mkdir(parents=True, exist_ok=True)
    tables = {t: derive(load_table(cfg, t)) for t in {v[0] for v in VARS}}
    roles = sorted(set().union(*[set(t.role) for t in tables.values() if len(t)]))
    written = []
    for role in roles:
        fig, axes = plt.subplots(len(VARS), 1, figsize=(8, 10.5), sharex=True, facecolor=SURFACE)
        any_data = False
        for ax, (table, var, label) in zip(axes, VARS):
            style(ax)
            df = tables[table]
            if df.empty or var not in df:
                ax.text(0.5, 0.5, f"{table} not available", transform=ax.transAxes, ha="center", color=MUTED)
                continue
            df = df[df.role == role]
            if events:
                df = df[df.event_id.isin(events)]
            if df.empty:
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", color=MUTED)
                continue
            any_data = True
            ev, ct = per_event_series(df, var)
            x = ev.columns.to_numpy()
            e_mean, c_mean = np.nanmean(ev.to_numpy(), 0), np.nanmean(ct.to_numpy(), 0)
            if len(ev) == 1:  # pilot: show each control day so the day-to-day spread is visible
                for _, cd in df[df.day_type == "control"].groupby("date"):
                    cs = cd.groupby("min_rel")[var].mean()
                    ax.plot(cs.index, cs.values, color=CTRL_C, linewidth=0.7, alpha=0.35)
            if len(ev) > 1:
                lo, hi = boot_ci(ev.to_numpy())
                ax.fill_between(x, lo, hi, color=EVENT_C, alpha=0.15, linewidth=0)
                lo, hi = boot_ci(ct.to_numpy())
                ax.fill_between(x, lo, hi, color=CTRL_C, alpha=0.15, linewidth=0)
            ax.plot(x, c_mean, color=CTRL_C, linewidth=2, label="Control days (mean)")
            ax.plot(x, e_mean, color=EVENT_C, linewidth=2, label="Event day")
            if var.startswith("depth") and log_depth(df[var]):  # e.g. ZQ0 after the decision (Open issue #22)
                ax.set_yscale("log")
                label += " — log scale"
            ax.set_ylabel(label, color=INK, fontsize=9)
        if not any_data:
            plt.close(fig)
            continue
        axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
        axes[-1].set_xlabel("Minutes relative to 14:00 ET (dashed: statement, dotted: press conference)",
                            color=INK, fontsize=9)
        fig.suptitle(f"{role} {title_suffix}", color=INK, fontsize=12, x=0.06, ha="left")
        fig.tight_layout()
        p = outdir / f"{role}.png"
        fig.savefig(p, dpi=130, facecolor=SURFACE)
        plt.close(fig)
        written.append(p)
    return written


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--event", default=None)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.full:
        w = plot(cfg, None, rpath(cfg, "reports/figures/full"), "— all events, 95% event-bootstrap CI")
    else:
        d = to_date(args.event or cfg["pilot"]["event_dates"][0])
        w = plot(cfg, [f"FOMC_{d:%Y%m%d}"], rpath(cfg, "reports/figures/pilot"), f"— FOMC {d} vs 5 control days")
    print("\n".join(map(str, w)))


if __name__ == "__main__":
    main()
