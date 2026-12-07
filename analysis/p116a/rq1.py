"""ANALYSIS_PLAN Phase 3: RQ1 liquidity withdrawal around the 14:00 FOMC statement.

    python -m p116a.rq1 --config analysis.yaml [--force]

Every main figure / table is computed for both control sets (§0.5, #40): incl (solid) and excl (dashed).
Events: main sample only (34; ZQ 29 incl / 20 excl; others 25 excl). 2017-06-14 drawn as a grey line
(incl) on the main figure, never in means or tests.

Pre-specified tests (§0.3), per role and control set, point estimate = mean over events, 95% CI =
event bootstrap (2000 draws):
  T1 withdraw  mean abnl(L1 depth, baseline-normalised) over [-10, -1] minus over [-60, -31]
  T2 early     mean abnl(L1 depth level) over [-30, -11]
  T3 halflife  minutes after 14:00 until the mean abnormal normalised L1 depth climbs back to half
               of its trough in [-10, +5] (CI: same statistic on bootstrap mean curves)
     band      first minute >= the trough after which the 95% band of the mean abnormal contains 0 for
               3 consecutive minutes
abnl_ = log difference (x100 = log points, ~%); abn_ = raw difference.

Figures (reports/figures/analysis/): rq1_main, rq1_forest, rq1_depth_tiers, rq1_seconds, rq1_recovery_groups,
rq1_mbo_forms, rq1_act_ratio, rq1_lambda, rq1_mtt_vol, rq1_hetero_{incl,excl}, rq1_zq0, rq1_presser
Tables (reports/tables/): rq1_tests, rq1_seconds_test, rq1_recovery, rq1_mbo_forms, rq1_lambda_windows,
rq1_zq0_ratio, rq1_presser
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import (APPX_C, CTRL_C, EVENT_C, INK, MUTED, SURFACE, event_bootstrap, fig_path, load_cfg, load_table,
                     parser, run_stage, style, write_table)

SETS = (("incl", "-"), ("excl", "--"))
GROUP_C = ["#2a78d6", "#eb6834", "#1a9a8a", "#8e5bd0"]


# ---- statistics (unit-tested) -------------------------------------------------------------------------
def window_diff(mat: pd.DataFrame, a, b) -> pd.Series:
    cols = np.asarray(mat.columns)
    wa = mat.loc[:, (cols >= a[0]) & (cols <= a[1])]
    wb = mat.loc[:, (cols >= b[0]) & (cols <= b[1])]
    return wa.mean(axis=1) - wb.mean(axis=1)


def window_mean(mat: pd.DataFrame, a) -> pd.Series:
    cols = np.asarray(mat.columns)
    return mat.loc[:, (cols >= a[0]) & (cols <= a[1])].mean(axis=1)


def boot_mean_ci(v, n: int, seed: int) -> tuple[float, float, float]:
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return (float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def halflife(curve: pd.Series, trough_win) -> float:
    c = curve.dropna()
    w = c.loc[trough_win[0]:trough_win[1]]
    if w.empty or w.min() >= 0:
        return np.nan
    tmin, depth = w.idxmin(), w.min()
    after = c.loc[tmin:]
    hit = after[after >= depth / 2]
    return float(hit.index[0]) if len(hit) else np.nan


def band_recovery(lo: pd.Series, hi: pd.Series, start, run: int) -> float:
    inside = ((lo <= 0) & (hi >= 0)).loc[start:]
    idx = inside.index.to_numpy()
    v = inside.to_numpy()
    for i in range(len(v) - run + 1):
        if v[i:i + run].all():
            return float(idx[i])
    return np.nan


def kyle_lambda(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """OLS slope with intercept, column by column (rows = observations), NaN rows dropped per column."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    ok = ~(np.isnan(y) | np.isnan(x))
    n = ok.sum(axis=0)
    xs, ys = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    with np.errstate(all="ignore"):
        mx, my = xs.sum(axis=0) / n, ys.sum(axis=0) / n
        sxy = (np.where(ok, (x - mx) * (y - my), 0.0)).sum(axis=0)
        sxx = (np.where(ok, (x - mx) ** 2, 0.0)).sum(axis=0)
        lam = sxy / sxx
    lam[n < 3] = np.nan
    return lam


def kyle_lambda_band(y: np.ndarray, x: np.ndarray, n: int, seed: int):
    """y, x: events x K x minutes (K = 1 for event days). Resample events (with all their rows)."""
    rng = np.random.default_rng(seed)
    e = y.shape[0]
    out = np.empty((n, y.shape[-1]))
    for b in range(n):
        idx = rng.integers(0, e, size=e)
        yy = y[idx].reshape(-1, y.shape[-1])
        xx = x[idx].reshape(-1, x.shape[-1])
        out[b] = kyle_lambda(yy, xx)
    return np.nanpercentile(out, 2.5, axis=0), np.nanpercentile(out, 97.5, axis=0)


# ---- data helpers --------------------------------------------------------------------------------------
class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        out = cfg["_out_dir"]
        self.abn = pd.read_parquet(out / "abn_minute.parquet")
        self.abs = pd.read_parquet(out / "abn_second.parquet")
        self.sample = pd.read_csv(cfg["_table_dir"] / "sample.csv")
        self.su = pd.read_parquet(out / "surprise.parquet")
        b = cfg["bootstrap"]
        self.B, self.seed = b["n"], b["seed"]
        self.reps = cfg["representatives"]
        self.roles = cfg["roles"]
        self.w = cfg["windows"]
        self.r = cfg["rq1"]

    def mat(self, var, role, ctrl_set, key="min_rel", sample="main", src=None) -> pd.DataFrame:
        a = self.abn if src is None else src
        d = a[(a.role == role) & (a.ctrl_set == ctrl_set) & (a["sample"] == sample)]
        m = d.pivot(index="event_id", columns=key, values=var)
        return m.dropna(how="all")


def band_curve(m: pd.DataFrame, B, seed):
    mean = m.mean(axis=0)
    lo, hi = event_bootstrap(m.to_numpy(), B, seed)
    return mean, pd.Series(lo, index=m.columns), pd.Series(hi, index=m.columns)


def draw(ax, ctx: Ctx, var, role, win, scale=1.0, key="min_rel", src=None, appendix=True, color=EVENT_C):
    n = {}
    for cs, ls in SETS:
        m = ctx.mat(var, role, cs, key, src=src)
        if m.empty:
            continue
        m = m.loc[:, (m.columns >= win[0]) & (m.columns <= win[1])]
        mean, lo, hi = band_curve(m, ctx.B, ctx.seed)
        ax.plot(mean.index, mean * scale, color=color, linestyle=ls, linewidth=1.6 if cs == "incl" else 1.3,
                label=f"{cs} (n={len(m)})")
        ax.fill_between(mean.index, lo * scale, hi * scale, color=color, alpha=0.16 if cs == "incl" else 0.08,
                        linewidth=0)
        n[cs] = len(m)
    if appendix:
        m = ctx.mat(var, role, "incl", key, sample="appendix", src=src)
        if not m.empty:
            m = m.loc[:, (m.columns >= win[0]) & (m.columns <= win[1])]
            ax.plot(m.columns, m.iloc[0] * scale, color=APPX_C, linewidth=0.8, alpha=0.8, label="2017-06-14")
    ax.axhline(0, color=MUTED, linewidth=0.6)
    return n


def save(fig, cfg, name):
    fig.savefig(fig_path(cfg, name), dpi=120, facecolor=SURFACE)
    plt.close(fig)


# ---- 3.1 / 3.2 -----------------------------------------------------------------------------------------
MAIN_PANELS = [("abnl_depth_L1_tw_bn", 100, "L1 depth, baseline-normalised\n(log points vs controls)"),
               ("abnl_depth_L1_tw", 100, "L1 depth level\n(log points vs controls)"),
               ("abn_spread_x_tw", 1, "Spread above 1 tick\n(ticks, event - controls)"),
               ("abn_car_x", 1, "Cancel / add excl. fill-related\n(event - controls)")]


def mark_auction(ax, label=False):
    """13:00 ET = min_rel -60: Treasury coupon auction results on ~54% of control days, never on event days."""
    ax.axvline(-60, color=CTRL_C, linewidth=0.9, linestyle=(0, (1, 2)))
    if label:
        ax.annotate("13:00 auction\nresults", xy=(-60, 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
                    textcoords="offset points", ha="left", va="top", fontsize=7, color=CTRL_C)


def fig_main(ctx: Ctx):
    win = ctx.w["minute_plot"]
    fig, axes = plt.subplots(len(MAIN_PANELS), len(ctx.reps), figsize=(13, 12), facecolor=SURFACE, sharex=True)
    for j, role in enumerate(ctx.reps):
        for i, (var, sc, lab) in enumerate(MAIN_PANELS):
            ax = axes[i, j]
            style(ax)
            draw(ax, ctx, var, role, win, sc)
            mark_auction(ax, label=(i == 0))
            if i == 0:
                ax.set_title(role, color=INK, fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel(lab, color=INK, fontsize=8.5)
    axes[0, 0].legend(frameon=False, fontsize=7.5)
    fig.supxlabel("Minutes relative to 14:00 ET (dashed vertical: statement, dotted: press conference, orange dotted "
                  "at -60: 13:00 Treasury auction results; incl and excl differ only there, see rq1_auction_zoom).\n"
                  "Lines: mean over events, solid = all control days (incl), dashed = non-auction controls (excl); "
                  "bands: event bootstrap 95%", color=INK, fontsize=8)
    fig.suptitle("RQ1 main figure: event day minus control days", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, ctx.cfg, "rq1_main")


def fig_auction_zoom(ctx: Ctx):
    """Why incl and excl differ: zoom on 12:50-13:15 ET. The 14:00 dip is the FOMC effect and is in both."""
    win = (-70, -45)
    panels = MAIN_PANELS[:2]
    fig, axes = plt.subplots(len(panels), len(ctx.reps), figsize=(13, 6.5), facecolor=SURFACE, sharex=True)
    for j, role in enumerate(ctx.reps):
        for i, (var, sc, lab) in enumerate(panels):
            ax = axes[i, j]
            style(ax, t0=False, presser=False)
            draw(ax, ctx, var, role, win, sc, appendix=False)
            mark_auction(ax, label=(i == 0))
            if role in ("ZT", "ZF", "ZN", "ZB"):
                ax.axvspan(-65, -55, color=MUTED, alpha=0.08, linewidth=0)
                if i == 0:
                    ax.text(-60, 0.04, "incl: set to NaN\n(treasury rule)", transform=ax.get_xaxis_transform(),
                            ha="center", fontsize=7, color=MUTED)
            if i == 0:
                ax.set_title(role, color=INK, fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel(lab, color=INK, fontsize=8.5)
            ax.set_xticks([-70, -65, -60, -55, -50, -45])
            ax.set_xticklabels(["12:50", "12:55", "13:00", "13:05", "13:10", "13:15"], fontsize=7.5)
    axes[0, 0].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Where incl and excl differ: 13:00 Treasury auction results (on ~54% of control days, no event day). "
                 "incl spikes up because the auction thins the control mean; excl drops auction control days",
                 color=INK, fontsize=9.5, x=0.01, ha="left")
    fig.supxlabel("Clock time ET; solid = incl (all control days), dashed = excl (non-auction control days)",
                  color=INK, fontsize=8.5)
    fig.tight_layout()
    save(fig, ctx.cfg, "rq1_auction_zoom")


def tests_table(ctx: Ctx) -> pd.DataFrame:
    rows = []
    base, wd, early, tr = ctx.w["baseline"], ctx.r["withdraw"], ctx.r["early"], ctx.r["trough"]
    for role in ctx.roles:
        for cs, _ in SETS:
            mb = ctx.mat("abnl_depth_L1_tw_bn", role, cs)
            ml = ctx.mat("abnl_depth_L1_tw", role, cs)
            if mb.empty:
                continue
            t1 = boot_mean_ci(window_diff(mb, wd, base) * 100, ctx.B, ctx.seed)
            t2 = boot_mean_ci(window_mean(ml, early) * 100, ctx.B, ctx.seed)
            m = mb.loc[:, (mb.columns >= -60) & (mb.columns <= 89)]
            mean, lo, hi = band_curve(m, ctx.B, ctx.seed)
            hl = halflife(mean, tr)
            rng = np.random.default_rng(ctx.seed)
            arr = m.to_numpy()
            hls = []
            for _ in range(ctx.B // 4):  # 500 draws: halflife on bootstrap mean curves
                idx = rng.integers(0, len(arr), len(arr))
                hls.append(halflife(pd.Series(np.nanmean(arr[idx], axis=0), index=m.columns), tr))
            hls = np.asarray(hls)
            ok = hls[~np.isnan(hls)]
            w = mean.loc[tr[0]:tr[1]]
            start = w.idxmin() if len(w) and w.min() < 0 else 0
            rows.append({"role": role, "ctrl_set": cs, "n_events": len(mb),
                         "T1_withdraw_lp": t1[0], "T1_lo": t1[1], "T1_hi": t1[2],
                         "T2_early_lp": t2[0], "T2_lo": t2[1], "T2_hi": t2[2],
                         "trough_min": float(start), "trough_lp": float(w.min() * 100) if len(w) else np.nan,
                         "T3_halflife_min": hl,
                         "T3_lo": float(np.percentile(ok, 2.5)) if len(ok) else np.nan,
                         "T3_hi": float(np.percentile(ok, 97.5)) if len(ok) else np.nan,
                         "T3_share_no_halflife": float(np.isnan(hls).mean()),
                         "band_recovery_min": band_recovery(lo, hi, start, ctx.r["band_run"])})
    return pd.DataFrame(rows)


def fig_forest(ctx: Ctx, t: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), facecolor=SURFACE, sharey=True)
    roles = ctx.roles[::-1]
    y = np.arange(len(roles))
    for ax, (k, title) in zip(axes, [("T1", "T1 withdrawal: [-10,-1] minus [-60,-31], normalised L1 depth"),
                                     ("T2", "T2 early: [-30,-11], L1 depth level")]):
        style(ax, t0=False, presser=False)
        ax.grid(axis="x", color="#e4e3df", linewidth=0.6)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        for off, (cs, ls), mk in ((0.15, SETS[0], "o"), (-0.15, SETS[1], "s")):
            d = t[t.ctrl_set == cs].set_index("role").reindex(roles)
            col = f"{k}_withdraw_lp" if k == "T1" else f"{k}_early_lp"
            ax.errorbar(d[col], y + off, xerr=[d[col] - d[f"{k}_lo"], d[f"{k}_hi"] - d[col]], fmt=mk,
                        color=EVENT_C if cs == "incl" else CTRL_C, ecolor=EVENT_C if cs == "incl" else CTRL_C,
                        markersize=5, capsize=2, linestyle="none", label=cs)
        ax.set_yticks(y)
        ax.set_yticklabels(roles, fontsize=8)
        ax.set_title(title, color=INK, fontsize=9, loc="left")
        ax.set_xlabel("Log points (≈ %), mean over events with 95% bootstrap CI", color=INK, fontsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, ctx.cfg, "rq1_forest")


# ---- 3.3 / 3.4 -----------------------------------------------------------------------------------------
def fig_depth_tiers(ctx: Ctx):
    win = ctx.w["minute_plot"]
    tiers = [("abnl_depth_L1_tw_bn", "L1", GROUP_C[0]), ("abnl_depth_L5_tw_bn", "L5", GROUP_C[1]),
             ("abnl_depth_L10_tw_bn", "L10", GROUP_C[2])]
    fig, axes = plt.subplots(2, len(ctx.reps), figsize=(13, 7.5), facecolor=SURFACE, sharex=True)
    for j, role in enumerate(ctx.reps):
        ax = axes[0, j]
        style(ax)
        for var, lab, c in tiers:
            for cs, ls in SETS:
                m = ctx.mat(var, role, cs)
                m = m.loc[:, (m.columns >= win[0]) & (m.columns <= win[1])]
                ax.plot(m.columns, m.mean(axis=0) * 100, color=c, linestyle=ls, linewidth=1.3,
                        label=f"{lab} {cs}" if j == 0 else None)
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.set_title(role, color=INK, fontsize=10, loc="left")
        ax2 = axes[1, j]
        style(ax2)
        draw(ax2, ctx, "abnl_conc_L1_L10", role, win, 100, appendix=False)
    axes[0, 0].set_ylabel("Normalised depth, log points vs controls", color=INK, fontsize=8.5)
    axes[1, 0].set_ylabel("L1 / L10 depth concentration,\nlog points vs controls", color=INK, fontsize=8.5)
    axes[0, 0].legend(frameon=False, fontsize=7, ncol=2)
    axes[1, 0].legend(frameon=False, fontsize=7)
    fig.supxlabel("Minutes relative to 14:00 ET; solid = incl, dashed = excl", color=INK, fontsize=8.5)
    fig.tight_layout()
    save(fig, ctx.cfg, "rq1_depth_tiers")


def seconds_part(ctx: Ctx) -> pd.DataFrame:
    win = ctx.w["second_plot"]
    panels = [("abnl_depth_L1_tw_bn", 100, "L1 depth, normalised (log points)"),
              ("abnl_depth_L5_tw_bn", 100, "L5 depth, normalised (log points)"),
              ("abn_spread_x_tw", 1, "Spread above 1 tick (ticks)")]
    fig, axes = plt.subplots(len(panels), len(ctx.reps), figsize=(13, 9), facecolor=SURFACE, sharex=True)
    for j, role in enumerate(ctx.reps):
        for i, (var, sc, lab) in enumerate(panels):
            ax = axes[i, j]
            style(ax, presser=False)
            draw(ax, ctx, var, role, win, sc, key="sec_rel", src=ctx.abs)
            if i == 0:
                ax.set_title(role, color=INK, fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel(lab, color=INK, fontsize=8.5)
    axes[0, 0].legend(frameon=False, fontsize=7.5)
    fig.supxlabel("Seconds relative to 14:00:00 ET; solid = incl, dashed = excl; bands: event bootstrap 95%",
                  color=INK, fontsize=8.5)
    fig.tight_layout()
    save(fig, ctx.cfg, "rq1_seconds")
    rows = []
    for role in ctx.roles:
        for cs, _ in SETS:
            m = ctx.mat("abnl_depth_L1_tw_bn", role, cs, key="sec_rel", src=ctx.abs)
            if m.empty:
                continue
            est = boot_mean_ci(window_diff(m, ctx.r["sec_withdraw"], ctx.r["sec_base"]) * 100, ctx.B, ctx.seed)
            rows.append({"role": role, "ctrl_set": cs, "n_events": len(m), "diff_lp": est[0], "lo": est[1],
                         "hi": est[2]})
    return pd.DataFrame(rows)


# ---- 3.5 recovery by group ---------------------------------------------------------------------------
def groups(ctx: Ctx) -> pd.DataFrame:
    s = ctx.sample[ctx.sample["sample"] == "main"].copy()
    med = s.pc1.abs().median()
    s["sep"] = np.where(s.has_sep, "SEP", "no SEP")
    s["surprise"] = np.where(s.pc1.abs() > med, "|pc1| above median", "|pc1| at/below median")
    return s[["event_id", "sep", "surprise", "cycle"]]


def event_halflives(ctx: Ctx, role, cs) -> pd.Series:
    m = ctx.mat("abnl_depth_L1_tw_bn", role, cs)
    m = m.loc[:, (m.columns >= -60) & (m.columns <= 89)]
    sm = m.T.rolling(3, center=True, min_periods=2).mean().T  # 3-minute smoothing per event
    return sm.apply(lambda r: halflife(r, ctx.r["trough"]), axis=1)


def recovery_part(ctx: Ctx, t: pd.DataFrame):
    g = groups(ctx)
    rows = []
    fig, axes = plt.subplots(len(ctx.reps), 3, figsize=(13, 9), facecolor=SURFACE)
    for i, role in enumerate(ctx.reps):
        for cs, _ in SETS:
            h = event_halflives(ctx, role, cs).rename("halflife").reset_index().merge(g, on="event_id")
            h["role"], h["ctrl_set"] = role, cs
            rows.append(h)
        hh = pd.concat([r for r in rows if r.role.iloc[0] == role])
        for j, gcol in enumerate(["sep", "surprise", "cycle"]):
            ax = axes[i, j]
            style(ax, t0=False, presser=False)
            levels = sorted(hh[gcol].dropna().unique())
            pos = np.arange(len(levels))
            for off, (cs, ls), c in ((-0.18, SETS[0], EVENT_C), (0.18, SETS[1], CTRL_C)):
                d = [hh[(hh.ctrl_set == cs) & (hh[gcol] == lv)].halflife.dropna().to_numpy() for lv in levels]
                bp = ax.boxplot(d, positions=pos + off, widths=0.32, patch_artist=True,
                                medianprops={"color": INK}, flierprops={"markersize": 3})
                for b in bp["boxes"]:
                    b.set(facecolor=c, edgecolor=c, alpha=0.7)
            ax.set_xticks(pos)
            ax.set_xticklabels(levels, fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"{role}: half-life (min after 14:00)", color=INK, fontsize=8.5)
            if i == 0:
                ax.set_title(f"By {gcol} (blue = incl, orange = excl)", color=INK, fontsize=9, loc="left")
    fig.suptitle("Event-level recovery half-life of normalised L1 depth (3-min smoothed); events without a "
                 "pre-statement drop are left out", color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, ctx.cfg, "rq1_recovery_groups")
    ev = pd.concat(rows)
    summ = (ev.groupby(["role", "ctrl_set"]).halflife
            .agg(n_with_drop="count", median="median", p25=lambda x: x.quantile(.25), p75=lambda x: x.quantile(.75))
            .reset_index())
    rec = t[["role", "ctrl_set", "trough_min", "trough_lp", "T3_halflife_min", "T3_lo", "T3_hi",
             "band_recovery_min"]].merge(summ, on=["role", "ctrl_set"], how="left")
    return rec


# ---- 3.6 / 3.7 / 3.9 ---------------------------------------------------------------------------------
MBO_PANELS = [("abnl_n_cancel_best", 100, "Cancels at best\n(log points)"),
              ("abnl_n_cancel_away", 100, "Cancels away from best\n(log points)"),
              ("abnl_qty_cancel", 100, "Cancelled quantity\n(log points)"),
              ("abn_fleeting_share_100ms", 100, "Fleeting share 100 ms\n(pp)"),
              ("abn_fleeting_share_1000ms", 100, "Fleeting share 1 s\n(pp)"),
              ("abnl_cancel_lifetime_med_ms", 100, "Median cancel lifetime\n(log points)")]


def grid_fig(ctx, panels, name, title, roles=None, win=None):
    roles = roles or ctx.reps
    win = win or ctx.w["minute_plot"]
    fig, axes = plt.subplots(len(panels), len(roles), figsize=(4.3 * len(roles), 2.3 * len(panels) + 1),
                             facecolor=SURFACE, sharex=True, squeeze=False)
    for j, role in enumerate(roles):
        for i, (var, sc, lab) in enumerate(panels):
            ax = axes[i, j]
            style(ax)
            draw(ax, ctx, var, role, win, sc, appendix=False)
            if i == 0:
                ax.set_title(role, color=INK, fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel(lab, color=INK, fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.supxlabel("Minutes relative to 14:00 ET; solid = incl, dashed = excl; bands: event bootstrap 95%",
                  color=INK, fontsize=8.5)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, ctx.cfg, name)


def mbo_table(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for role in ctx.reps:
        for cs, _ in SETS:
            r = {"role": role, "ctrl_set": cs}
            for var, sc, _ in MBO_PANELS:
                m = ctx.mat(var, role, cs)
                r[f"{var}_pre10"] = float(window_mean(m, ctx.r["withdraw"]).mean() * sc)
                r[f"{var}_post5"] = float(window_mean(m, (0, 4)).mean() * sc)
            rows.append(r)
    return pd.DataFrame(rows)


# ---- 3.8 Kyle lambda ---------------------------------------------------------------------------------
def lambda_part(ctx: Ctx):
    cfg = ctx.cfg
    p = pd.read_parquet(cfg["_out_dir"] / "panel_minute.parquet",
                        columns=["event_id", "role", "day_type", "control_rank", "date", "instrument_id", "sample",
                                 "min_rel", "mid_eom", "ffilled", "vol_buy", "vol_sell", "auction_1pm"])
    p = p[(p["sample"] == "main") & p.role.isin(ctx.reps)]
    defs = load_table(cfg, "definitions", columns=["date", "instrument_id", "min_price_increment"])
    tick = defs.drop_duplicates(["date", "instrument_id"]).rename(columns={"min_price_increment": "tick"})
    p = p.merge(tick, on=["date", "instrument_id"], how="left").sort_values(
        ["event_id", "role", "control_rank", "min_rel"])
    g = p.groupby(["event_id", "role", "control_rank"])
    p["dmid"] = (p.mid_eom - g.mid_eom.shift(1)) / p.tick
    bad = (p.ffilled == 1) | (g.ffilled.shift(1) == 1)
    p.loc[bad, "dmid"] = np.nan
    p["nb"] = (p.vol_buy - p.vol_sell) / ctx.r["lambda_per"]
    win = ctx.w["minute_plot"]
    mins = np.arange(win[0], win[1] + 1)
    p = p[p.min_rel.between(*win)]
    windows = {"[-60,-31]": (-60, -31), "[-10,-1]": (-10, -1), "[0,4]": (0, 4), "[5,30]": (5, 30)}

    def cube(d, K):
        evs = sorted(d.event_id.unique())
        y = np.full((len(evs), K, len(mins)), np.nan)
        x = y.copy()
        for a, (eid, ge) in enumerate(d.groupby("event_id")):
            for b, (_, gk) in enumerate(ge.groupby("control_rank")):
                if b >= K:
                    break
                s = gk.set_index("min_rel").reindex(mins)
                y[a, b], x[a, b] = s.dmid.to_numpy(), s.nb.to_numpy()
        return y, x

    fig, axes = plt.subplots(1, len(ctx.reps), figsize=(13, 4.2), facecolor=SURFACE)
    rows = []
    for ax, role in zip(axes, ctx.reps):
        style(ax)
        d = p[p.role == role]
        series = {"event": d[d.day_type == "event"],
                  "control incl": d[d.day_type == "control"],
                  "control excl": d[(d.day_type == "control") & (d.auction_1pm == 0)]}
        for lab, dd in series.items():
            K = 1 if lab == "event" else 5
            y, x = cube(dd, K)
            lam = kyle_lambda(y.reshape(-1, len(mins)), x.reshape(-1, len(mins)))
            lo, hi = kyle_lambda_band(y, x, ctx.B // 4, ctx.seed)
            c = EVENT_C if lab == "event" else CTRL_C
            ls = "--" if lab.endswith("excl") else "-"
            ax.plot(mins, lam, color=c, linestyle=ls, linewidth=1.3, label=lab)
            ax.fill_between(mins, lo, hi, color=c, alpha=0.12 if ls == "-" else 0.06, linewidth=0)
            for wn, (a, b) in windows.items():
                sel = (mins >= a) & (mins <= b)
                yy, xx = y[:, :, sel].reshape(-1), x[:, :, sel].reshape(-1)
                lw = kyle_lambda(yy[:, None], xx[:, None])[0]
                rows.append({"role": role, "series": lab, "window": wn, "lambda": lw,
                             "n_obs": int((~np.isnan(yy) & ~np.isnan(xx)).sum())})
        ax.set_title(role, color=INK, fontsize=10, loc="left")
        ax.set_yscale("symlog", linthresh=0.01)
        ax.axhline(0, color=MUTED, linewidth=0.6)
    axes[0].set_ylabel(f"Kyle's λ: ticks per {ctx.r['lambda_per']} contracts net buying\n(symlog scale)",
                       color=INK, fontsize=8.5)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.supxlabel("Minutes relative to 14:00 ET; per-minute OLS across events (controls pooled); "
                  "bands: event bootstrap 95% (500 draws)", color=INK, fontsize=8.5)
    fig.tight_layout()
    save(fig, cfg, "rq1_lambda")
    return pd.DataFrame(rows)


# ---- 3.10 heterogeneity ------------------------------------------------------------------------------
def hetero(ctx: Ctx):
    g = groups(ctx)
    win = ctx.w["minute_plot"]
    for cs, ls in SETS:
        fig, axes = plt.subplots(3, len(ctx.reps), figsize=(13, 10), facecolor=SURFACE, sharex=True)
        for j, role in enumerate(ctx.reps):
            m = ctx.mat("abnl_depth_L1_tw_bn", role, cs)
            m = m.loc[:, (m.columns >= win[0]) & (m.columns <= win[1])]
            gm = g.set_index("event_id").reindex(m.index)
            for i, gcol in enumerate(["sep", "surprise", "cycle"]):
                ax = axes[i, j]
                style(ax)
                levels = [lv for lv in (["hike", "hold", "cut", "y2026"] if gcol == "cycle"
                                        else sorted(gm[gcol].dropna().unique())) if lv in set(gm[gcol])]
                for k, lv in enumerate(levels):
                    mm = m[gm[gcol] == lv]
                    mean, lo, hi = band_curve(mm, ctx.B, ctx.seed)
                    ax.plot(mean.index, mean * 100, color=GROUP_C[k], linestyle=ls, linewidth=1.4,
                            label=f"{lv} (n={len(mm)})")
                    ax.fill_between(mean.index, lo * 100, hi * 100, color=GROUP_C[k], alpha=0.10, linewidth=0)
                ax.axhline(0, color=MUTED, linewidth=0.6)
                ax.legend(frameon=False, fontsize=6.5)
                if i == 0:
                    ax.set_title(role, color=INK, fontsize=10, loc="left")
                if j == 0:
                    ax.set_ylabel(f"By {gcol}\nnormalised L1 depth, log points", color=INK, fontsize=8.5)
        fig.suptitle(f"Heterogeneity ({cs} control set): no between-group tests (8-18 events per group)",
                     color=INK, fontsize=11, x=0.01, ha="left")
        fig.supxlabel("Minutes relative to 14:00 ET", color=INK, fontsize=8.5)
        fig.tight_layout()
        save(fig, ctx.cfg, f"rq1_hetero_{cs}")


# ---- 3.11 ZQ0 ------------------------------------------------------------------------------------------
def zq0_part(ctx: Ctx) -> pd.DataFrame:
    cfg = ctx.cfg
    p = pd.read_parquet(cfg["_out_dir"] / "panel_minute.parquet",
                        columns=["event_id", "role", "day_type", "control_rank", "sample", "min_rel", "depth_L1_tw",
                                 "auction_1pm"])
    p = p[(p["sample"] == "main") & p.role.isin(["ZQ0", "ZQ1"])]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), facecolor=SURFACE)
    for ax, role in zip(axes[:2], ["ZQ0", "ZQ1"]):
        style(ax)
        d = p[(p.role == role) & p.min_rel.between(-60, 60)]
        for dt, c in (("event", EVENT_C), ("control", CTRL_C)):
            s = d[d.day_type == dt].groupby("min_rel").depth_L1_tw.apply(lambda x: np.exp(np.log(x[x > 0]).mean()))
            ax.plot(s.index, s.values, color=c, linewidth=1.5, label=f"{dt} days (geometric mean)")
        ax.set_yscale("log")
        ax.set_title(f"{role}: L1 depth level (log scale)", color=INK, fontsize=9.5, loc="left")
        ax.legend(frameon=False, fontsize=7.5)
    z = p[p.role == "ZQ0"]
    pre = z[z.min_rel.between(-60, -31)].groupby(["event_id", "day_type", "control_rank"]).depth_L1_tw.mean()
    post = z[z.min_rel.between(50, 60)].groupby(["event_id", "day_type", "control_rank"]).depth_L1_tw.mean()
    r = (post / pre).rename("ratio").reset_index()
    ev = r[r.day_type == "event"][["event_id", "ratio"]]
    ct = r[r.day_type == "control"].groupby("event_id").ratio.median().rename("ratio_control_median")
    su = ctx.su[["event_id", "days_left", "date"]]
    out = ev.merge(ct, on="event_id", how="left").merge(su, on="event_id")
    ax = axes[2]
    style(ax, t0=False, presser=False)
    ax.scatter(out.days_left, out.ratio, color=EVENT_C, s=24, label="Event day")
    ax.scatter(out.days_left, out.ratio_control_median, color=CTRL_C, s=16, marker="s", label="Controls (median)")
    ax.set_yscale("log")
    ax.set_xlabel("Days left in the month (D - d)", color=INK, fontsize=8.5)
    ax.set_ylabel("ZQ0 depth [+50,+60] / [-60,-31]", color=INK, fontsize=8.5)
    ax.set_title("ZQ0 post-statement depth surge vs days left", color=INK, fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, cfg, "rq1_zq0")
    rho = out[["days_left", "ratio"]].corr(method="spearman").iloc[0, 1]
    out["spearman_days_left_vs_ratio"] = rho
    return out.sort_values("date")


# ---- 3.12 press conference ---------------------------------------------------------------------------
def presser_part(ctx: Ctx) -> pd.DataFrame:
    roles = ["ZT", "ZN", "SR3_1", "ES"]
    grid_fig(ctx, [("abn_car_x", 1, "Cancel / add excl. fill\n(event - controls)"),
                   ("abnl_n_cancel", 100, "Cancels (log points)")],
             "rq1_presser", "Press conference (14:30): second cancellation spike?", roles=roles, win=(15, 45))
    rows = []
    for role in ctx.roles:
        for cs, _ in SETS:
            for var, sc in (("abn_car_x", 1), ("abnl_n_cancel", 100)):
                m = ctx.mat(var, role, cs)
                if m.empty:
                    continue
                est = boot_mean_ci(window_diff(m, ctx.r["presser"], ctx.r["presser_ref"]) * sc, ctx.B, ctx.seed)
                rows.append({"role": role, "ctrl_set": cs, "var": var, "diff_28_32_vs_20_27": est[0],
                             "lo": est[1], "hi": est[2]})
    return pd.DataFrame(rows)


def main() -> None:
    args = parser(__doc__).parse_args()
    cfg = load_cfg(args.config)
    out = cfg["_out_dir"]
    tabs = ["rq1_tests", "rq1_seconds_test", "rq1_recovery", "rq1_mbo_forms", "rq1_lambda_windows", "rq1_zq0_ratio",
            "rq1_presser"]
    figs = ["rq1_main", "rq1_auction_zoom", "rq1_forest", "rq1_depth_tiers", "rq1_seconds", "rq1_recovery_groups", "rq1_mbo_forms",
            "rq1_act_ratio", "rq1_lambda", "rq1_mtt_vol", "rq1_hetero_incl", "rq1_hetero_excl", "rq1_zq0",
            "rq1_presser"]
    inputs = [out / "abn_minute.parquet", out / "abn_second.parquet", out / "surprise.parquet",
              out / "panel_minute.parquet", cfg["_table_dir"] / "sample.csv"]
    outputs = [cfg["_table_dir"] / f"{t}.csv" for t in tabs] + [fig_path(cfg, f) for f in figs]

    def fn():
        ctx = Ctx(cfg)
        fig_main(ctx)
        fig_auction_zoom(ctx)
        t = tests_table(ctx)
        write_table(cfg, t, "rq1_tests", floatfmt=".2f")
        fig_forest(ctx, t)
        fig_depth_tiers(ctx)
        write_table(cfg, seconds_part(ctx), "rq1_seconds_test", floatfmt=".2f")
        write_table(cfg, recovery_part(ctx, t), "rq1_recovery", floatfmt=".2f")
        grid_fig(ctx, MBO_PANELS, "rq1_mbo_forms", "How liquidity is withdrawn (MBO): event day minus controls")
        write_table(cfg, mbo_table(ctx), "rq1_mbo_forms", floatfmt=".2f")
        grid_fig(ctx, [("abnl_act_ratio", 100, "(add+cancel+modify) / MBP-10 updates\n(log points)")],
                 "rq1_act_ratio", "Activity outside the top 10 levels (proxy, #29): descriptive only", roles=ctx.roles)
        write_table(cfg, lambda_part(ctx), "rq1_lambda_windows", floatfmt=".4f")
        grid_fig(ctx, [("abnl_mtt", 100, "Messages per trade\n(log points)"), ("abnl_rv_1s", 100, "Realised var 1 s\n(log points)"),
                       ("abnl_volume", 100, "Volume (log points)")], "rq1_mtt_vol",
                 "Message-to-trade, volatility, volume: event day minus controls")
        hetero(ctx)
        write_table(cfg, zq0_part(ctx), "rq1_zq0_ratio", floatfmt=".3f")
        write_table(cfg, presser_part(ctx), "rq1_presser", floatfmt=".2f")
        return {"tables": len(tabs), "figures": len(figs)}

    run_stage(cfg, "rq1", {"rq1": cfg["rq1"], "boot": cfg["bootstrap"], "windows": cfg["windows"]}, inputs, outputs,
              fn, args.force)


if __name__ == "__main__":
    main()
