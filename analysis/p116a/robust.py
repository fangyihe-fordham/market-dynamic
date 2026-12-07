"""ANALYSIS_PLAN Phase 5: robustness of the pre-specified RQ1 / RQ2 results (5.1-5.6).

    python -m p116a.robust --config analysis.yaml [--force]

RQ1 tests T1 (withdrawal), T2 (early, level), T3 (recovery half-life) are recomputed from panel_minute
for every role, both control sets, under each setting (one change at a time vs `main`):
  main         K = 5, log difference, baseline [-60, -31], treasury [-65, -55] NaN (incl), treasury +50 cut
  K3           only control_rank <= 3 (excl then drops auction days among them; K rule 3 / 2 unchanged)  5.1
  raw_diff     raw difference instead of log difference (ZQ0/ZQ1 stay log, §0.2 rule 3)                  5.1
  base_90_61   baseline window [-90, -61] (normalisation and the T1 reference window)                       5.1
  drop_nt      drop (event, role) with a non-trading minute on the event day or any of its control days  5.2
  drop_lat     drop minutes whose lat_p99_us exceeds the role's control-day 99th percentile (all days)    5.2
  treas_no_auction_nan  incl without the treasury [-65, -55] NaN rule (treasuries only)                    5.3
  treas_no_cut treasury depth after +50 kept (from data/features, treasuries only; affects T3)              5.3
  same_contract ES/NQ: only events whose 5 control days trade the event-day contract (#25)                 5.4
Units: log versions in log points (x100); raw_diff T1 in percentage points of the baseline, T2 in contracts.
RQ2 (ES, raw signal, [13:40, 14:00)): trade OFI and add/cancel OFI vs pc1_post and ES [0, +10] return under
main / drop_nt / drop_lat; plus y = pc1 and mp1.
5.5 figure: event-day curves of 2017-06-14 and 2022-06-15 (no controls for 2022-06-15) next to the main mean.
5.6 tables: robust_long (every number), robust_summary (one row per conclusion x role x set, one column per
setting, plus a verdict).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from .common import (APPX_C, CTRL_C, EVENT_C, INK, MUTED, SURFACE, TREASURIES, event_bootstrap, fig_path, load_cfg,
                     load_table, parser, run_stage, style, write_table)
from .panel import baseline_normalize
from .rq1 import boot_mean_ci, halflife, window_diff, window_mean
from .rq2 import OFI_WIN, boot_corr_ci, lofi_count, perm_p, trade_ofi

DAYK = ["event_id", "role", "day_type", "control_rank"]
SETS = ("incl", "excl")
LEVEL = "depth_L1_tw"
SETTINGS = ["main", "K3", "raw_diff", "base_90_61", "drop_nt", "drop_lat", "treas_no_auction_nan", "treas_no_cut",
            "same_contract", "placebo_rank1", "placebo_first_noauc"]
PLACEBO = ("placebo_rank1", "placebo_first_noauc")  # 5.7: not part of the robust verdict, reported beside it
FAR = {"placebo_last": "last", "placebo_last_noauc": "last_noauc"}  # placebo_sr3_far only, not in SETTINGS
FAR_ROLES = ["SR3_0", "SR3_1", "SR3_2", "SR3_3"]
ONLY = {"treas_no_auction_nan": set(TREASURIES), "treas_no_cut": set(TREASURIES), "same_contract": {"ES", "NQ"}}
T3_DRAWS = 500


# ---- helpers (unit-tested) ------------------------------------------------------------------------------
def pick_controls(p: pd.DataFrame, k: int, ctrl_set: str) -> pd.DataFrame:
    keep = (p.day_type == "event") | (p.control_rank <= k)
    if ctrl_set == "excl":
        keep &= (p.day_type == "event") | (p.auction_1pm == 0)
    return p[keep]


def abn_matrix(p: pd.DataFrame, col: str, kmin: int, log: bool) -> pd.DataFrame:
    """events x min_rel: event value minus control mean (log or raw); NaN where fewer than kmin control days."""
    ev = p[p.day_type == "event"].pivot_table(index="event_id", columns="min_rel", values=col, dropna=False)
    c = p[p.day_type == "control"]
    cm = c.groupby(["event_id", "min_rel"])[col].mean().unstack("min_rel").reindex_like(ev)
    k = c.groupby("event_id").control_rank.nunique().reindex(ev.index).fillna(0)
    if log:
        with np.errstate(all="ignore"):
            out = np.log(ev.where(ev > 0)) - np.log(cm.where(cm > 0))
    else:
        out = ev - cm
    out.loc[k < kmin] = np.nan
    return out


def as_placebo(p: pd.DataFrame, rank=1) -> pd.DataFrame:
    """5.7: control day `rank` (an int, or a Series event_id -> rank) becomes a pseudo event day; the true event
    day is dropped and the other control days stay controls."""
    q = p[p.control_rank != 0].copy()
    r = q.event_id.map(rank) if isinstance(rank, pd.Series) else rank
    q.loc[q.control_rank == r, "day_type"] = "event"
    return q[q.event_id.isin(q.loc[q.day_type == "event", "event_id"])]


def pseudo_rank(p: pd.DataFrame, which: str) -> pd.Series:
    """event_id -> control_rank of the pseudo event day: 'first_noauc' / 'last_noauc' = nearest / farthest control
    day without a 13:00 auction; 'last' = farthest control day."""
    c = p[p.day_type == "control"]
    if which != "last":
        c = c[c.auction_1pm == 0]
    g = c.groupby("event_id").control_rank
    return g.min() if which == "first_noauc" else g.max()


def boot_p(v, n: int, seed: int) -> float:
    """Two-sided percentile-bootstrap p for mean = 0 (same draws as rq1.boot_mean_ci); floor 1/n."""
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(min(1.0, max(2 * min((m <= 0).mean(), (m >= 0).mean()), 1 / n)))


def holm(p) -> list:
    p = np.asarray(p, dtype=float)
    ok = np.where(~np.isnan(p))[0]
    out = np.full(len(p), np.nan)
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out.tolist()


def latency_mask(p: pd.DataFrame, q: float = 0.99) -> pd.Series:
    """True where lat_p99_us exceeds the role's control-day q-quantile."""
    thr = p[p.day_type == "control"].groupby("role").lat_p99_us.quantile(q)
    return p.lat_p99_us > p.role.map(thr)


def same_contract(p: pd.DataFrame) -> pd.Series:
    s = p.drop_duplicates(DAYK)
    ev = s[s.day_type == "event"].set_index(["event_id", "role"]).raw_symbol
    c = s[s.day_type == "control"]
    same = c.raw_symbol.to_numpy() == ev.reindex(pd.MultiIndex.from_frame(c[["event_id", "role"]])).to_numpy()
    return c.assign(same=same).groupby(["event_id", "role"]).same.all()


def nt_pairs(p: pd.DataFrame) -> set:
    return set(map(tuple, p.loc[p.nt_flag == 1, ["event_id", "role"]].drop_duplicates().to_numpy()))


def rebase(p: pd.DataFrame, col: str, win) -> pd.DataFrame:
    p = p.drop(columns=[c for c in (f"{col}_base", f"{col}_bn") if c in p.columns])
    return baseline_normalize(p, [col], tuple(win))


# ---- data ------------------------------------------------------------------------------------------------
class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        out = cfg["_out_dir"]
        cols = DAYK + ["min_rel", "sample", "date", "raw_symbol", "auction_1pm", "nt_flag", "lat_p99_us", LEVEL]
        p = pd.read_parquet(out / "panel_minute.parquet", columns=cols)
        self.p = p[p["sample"] == "main"].reset_index(drop=True)
        self.uncut = self._uncut_treasuries()
        self.su = pd.read_parquet(out / "surprise.parquet").query("sample == 'main'").set_index("event_id")
        b = cfg["bootstrap"]
        self.B, self.seed = b["n"], b["seed"]
        self.kmin = {"incl": cfg["sample"]["min_controls"], "excl": cfg["sample"]["min_controls_excl"]}
        self.w, self.r = cfg["windows"], cfg["rq1"]
        self.roles, self.zq = cfg["roles"], set(cfg["zq_roles"])
        self.lat = latency_mask(self.p)
        self.nt = nt_pairs(self.p)
        self.same = same_contract(self.p)

    def _uncut_treasuries(self) -> pd.Series:
        f = load_table(self.cfg, "mbp_minute", columns=["event_id", "role", "day_type", "date", "min_rel", LEVEL])
        f = f[f.role.isin(TREASURIES)]
        k = ["event_id", "role", "day_type", "date", "min_rel"]
        m = self.p[k].reset_index().merge(f, on=k, how="left").set_index("index")[LEVEL]
        return m.reindex(self.p.index)

    def frame(self, setting: str, role: str, cs: str) -> pd.DataFrame:
        p = self.p[self.p.role == role].copy()
        if setting == "treas_no_cut":
            p[LEVEL] = self.uncut.loc[p.index]
        if setting == "drop_lat":
            p.loc[self.lat.loc[p.index], LEVEL] = np.nan
        if setting == "drop_nt":
            p = p[~pd.Series(list(zip(p.event_id, p.role)), index=p.index).isin(self.nt)]
        if setting == "same_contract":
            ok = self.same.xs(role, level="role")
            p = p[p.event_id.isin(ok[ok].index)]
        if setting == "placebo_rank1":
            p = as_placebo(p)
        if setting == "placebo_first_noauc":  # diagnostic: pseudo event day without a 13:00 auction, like real events
            p = as_placebo(p, pseudo_rank(p, "first_noauc"))
        if setting in FAR:  # SR3 diagnostic (2026-11-19): farthest control day as pseudo event day
            p = as_placebo(p, pseudo_rank(p, FAR[setting]))
        p = pick_controls(p, 3 if setting == "K3" else 5, cs)
        base = self.r.get("baseline_alt", (-90, -61)) if setting == "base_90_61" else self.w["baseline"]
        return rebase(p, LEVEL, base), tuple(base)

    def matrices(self, setting, role, cs):
        p, base = self.frame(setting, role, cs)
        log = setting != "raw_diff" or role in self.zq
        mb = abn_matrix(p, f"{LEVEL}_bn", self.kmin[cs], log)
        ml = abn_matrix(p, LEVEL, self.kmin[cs], log)
        if cs == "incl" and role in TREASURIES and setting != "treas_no_auction_nan":
            win = self.w["treasury_auction"]
            for m in (mb, ml):
                m.loc[:, (m.columns >= win[0]) & (m.columns <= win[1])] = np.nan
        keep = mb.notna().any(axis=1)
        return mb[keep], ml[keep], base


# ---- RQ1 -------------------------------------------------------------------------------------------------
def t3(m: pd.DataFrame, trough, n, seed):
    m = m.loc[:, (m.columns >= -60) & (m.columns <= 89)]
    hl = halflife(m.mean(axis=0), trough)
    rng = np.random.default_rng(seed)
    arr = m.to_numpy()
    hls = np.array([halflife(pd.Series(np.nanmean(arr[rng.integers(0, len(arr), len(arr))], axis=0), index=m.columns),
                             trough) for _ in range(n)])
    ok = hls[~np.isnan(hls)]
    return hl, (np.percentile(ok, 2.5) if len(ok) else np.nan), (np.percentile(ok, 97.5) if len(ok) else np.nan)


def rq1_rows(ctx: Ctx) -> list[dict]:
    rows = []
    for setting in SETTINGS:
        for role in ctx.roles:
            if setting in ONLY and role not in ONLY[setting]:
                continue
            for cs in SETS:
                mb, ml, base = ctx.matrices(setting, role, cs)
                if mb.empty:
                    continue
                sc = 100.0
                v1 = window_diff(mb, ctx.r["withdraw"], base) * sc
                t1 = boot_mean_ci(v1, ctx.B, ctx.seed)
                lvl_scale = 100.0 if (setting != "raw_diff" or role in ctx.zq) else 1.0
                v2 = window_mean(ml, ctx.r["early"]) * lvl_scale
                t2 = boot_mean_ci(v2, ctx.B, ctx.seed)
                common = {"setting": setting, "role": role, "ctrl_set": cs, "n": len(mb)}
                rows += [{**common, "test": "T1", "est": t1[0], "lo": t1[1], "hi": t1[2],
                          "p_boot": boot_p(v1, ctx.B, ctx.seed)},
                         {**common, "test": "T2", "est": t2[0], "lo": t2[1], "hi": t2[2],
                          "p_boot": boot_p(v2, ctx.B, ctx.seed)}]
                if setting not in PLACEBO:
                    h = t3(mb, ctx.r["trough"], T3_DRAWS, ctx.seed)
                    rows.append({**common, "test": "T3", "est": h[0], "lo": h[1], "hi": h[2]})
    return rows


def far_rows(ctx: Ctx) -> pd.DataFrame:
    """SR3 placebo bias by pseudo-event-day distance: nearest (rank1 / first_noauc, from robust_long) vs farthest
    (literal last rank / farthest non-auction day). T1 only, log points."""
    rows = []
    for setting in ("placebo_rank1", "placebo_first_noauc", *FAR):
        for role in FAR_ROLES:
            for cs in SETS:
                mb, _, base = ctx.matrices(setting, role, cs)
                if mb.empty:
                    continue
                v = window_diff(mb, ctx.r["withdraw"], base) * 100.0
                t = boot_mean_ci(v, ctx.B, ctx.seed)
                rows.append({"setting": setting, "role": role, "ctrl_set": cs, "n": len(mb), "est": t[0],
                             "lo": t[1], "hi": t[2], "p_boot": boot_p(v, ctx.B, ctx.seed)})
    return pd.DataFrame(rows)


# ---- RQ2 -------------------------------------------------------------------------------------------------
def rq2_rows(ctx: Ctx) -> list[dict]:
    cols = ["event_id", "role", "day_type", "min_rel", "vol_buy", "vol_sell", "n_add_bid", "n_cancel_bid",
            "n_add_ask", "n_cancel_ask", "n_add", "n_cancel", "nt_flag", "lat_p99_us", "sample", "mid_eom", "ffilled"]
    p = pd.read_parquet(ctx.cfg["_out_dir"] / "panel_minute.parquet", columns=cols)
    lat = latency_mask(pd.read_parquet(ctx.cfg["_out_dir"] / "panel_minute.parquet",
                                       columns=["role", "day_type", "lat_p99_us"]))
    p = p.assign(lat_bad=lat)
    p = p[(p["sample"] == "main") & (p.role == "ES")]
    ev = p[p.day_type == "event"]
    ret = pd.read_csv(ctx.cfg["_table_dir"] / "surprise_post_ret.csv").query("role == 'ES'").set_index("event_id").ret_10_bp
    rows = []
    for setting in ["main", "drop_nt", "drop_lat"]:
        e = ev
        if setting == "drop_nt":
            e = e[~e.event_id.isin({k for k, r in ctx.nt if r == "ES"})]
        if setting == "drop_lat":
            e = e[~e.lat_bad]
        for fam, f in [("trade_OFI", trade_ofi), ("addcancel_OFI", lofi_count)]:
            x = f(e, OFI_WIN["main"], ["event_id"]).reindex(ctx.su.index)
            ys = {"pc1_post": ctx.su.pc1_post, "ret10_ES": ret.reindex(ctx.su.index)}
            if setting == "main":
                ys.update({"pc1": ctx.su.pc1, "mp1": ctx.su.mp1})
            for y, yv in ys.items():
                r, lo, hi = boot_corr_ci(yv.to_numpy(), x.to_numpy(), ctx.B, ctx.seed)
                rows.append({"setting": setting if y in ("pc1_post", "ret10_ES") else f"y_{y}", "role": "ES",
                             "ctrl_set": "raw", "test": f"RQ2 {fam} vs {'surprise' if y != 'ret10_ES' else 'ret10_ES'}",
                             "n": int(np.isfinite(x.to_numpy() * yv.to_numpy()).sum()), "est": r, "lo": lo, "hi": hi,
                             "p_perm": perm_p(yv.to_numpy(), x.to_numpy(), 5000, ctx.seed)})
    return rows


# ---- 5.6 summary -------------------------------------------------------------------------------------------
def verdict(g: pd.DataFrame) -> str:
    if g.test.iloc[0] == "T3":  # half-life is scale dependent: log settings and raw_diff reported apart
        lg = g[g.setting != "raw_diff"]
        ok = lg.dropna(subset=["est"])
        out = f"log settings {ok.est.min():.0f}-{ok.est.max():.0f} min" if len(ok) else "no half-life in any log setting"
        if len(ok) and (miss := lg.loc[lg.est.isna(), "setting"].tolist()):
            out += f" (none in {', '.join(miss)})"
        rd = g.loc[g.setting == "raw_diff", "est"]
        if len(rd):
            out += f"; raw_diff {rd.iloc[0]:.0f} min" if pd.notna(rd.iloc[0]) else "; raw_diff: none within +89"
        return out
    pl = g[g.setting.isin(PLACEBO)].dropna(subset=["est"])
    g = g[~g.setting.isin(PLACEBO)].dropna(subset=["est"])
    if g.empty:
        return ""
    v = _verdict(g)
    if len(pl):
        bad = pl[(pl.lo > 0) | (pl.hi < 0)].setting.tolist()
        if g.test.iloc[0] == "T1" and v == "robust" and "placebo_rank1" in bad:
            v = "robust in all settings, but placebo significant"
        v += "; placebo CI contains 0" if not bad else f"; placebo significant in {', '.join(bad)}"
        v += f" (max |placebo| {pl.est.abs().max():.0f} vs min |estimate| {g.est.abs().min():.0f})"
    return v


def _verdict(g: pd.DataFrame) -> str:
    sig = (g.lo > 0) | (g.hi < 0)
    same_sign = (np.sign(g.est) == np.sign(g.loc[g.setting.isin(["main"]), "est"].iloc[0] if (g.setting == "main").any()
                                           else g.est.iloc[0])).all()
    if sig.all() and same_sign:
        return "robust"
    if not sig.any():
        return "not significant in any setting"
    main_sig = bool(sig[g.setting == "main"].any())
    return ("main significant; not in " if main_sig else "main not significant; significant in ") + \
        ", ".join(g.loc[sig != main_sig, "setting"])


def summary(long: pd.DataFrame) -> pd.DataFrame:
    l = long.copy()
    l["cell"] = l.apply(lambda r: "" if pd.isna(r.est) else f"{r.est:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]"
                        if not r.test.startswith("RQ2") else f"{r.est:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", axis=1)
    w = l.pivot_table(index=["test", "role", "ctrl_set"], columns="setting", values="cell", aggfunc="first")
    order = [s for s in SETTINGS + ["y_pc1", "y_mp1"] if s in w.columns]
    w = w[order]
    v = pd.Series({k: verdict(g) for k, g in long.groupby(["test", "role", "ctrl_set"])}, name="verdict")
    v.index.names = ["test", "role", "ctrl_set"]
    m = long[long.setting == "main"].set_index(["test", "role", "ctrl_set"])
    extra = pd.DataFrame(index=w.index)
    extra["p_main"] = m.p_boot.reindex(w.index).map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    extra["p_holm_T2"] = m.p_holm.reindex(w.index).map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    extra["direction_vs_hypothesis"] = [direction(long, k) for k in w.index]
    return w.join(extra).join(v).reset_index().fillna("")


def direction(long: pd.DataFrame, key) -> str:
    """5.9: RQ2 point estimates vs the hypothesis (OFI > 0 -> dovish surprise, price up)."""
    test = key[0]
    if not test.startswith("RQ2"):
        return ""
    exp = -1 if test.endswith("surprise") else 1
    g = long[(long.test == test) & (long.role == key[1]) & (long.ctrl_set == key[2])]
    main = g[g.setting == "main"].est.iloc[0]
    agree = int((np.sign(g.est) == exp).sum())
    return f"main {'consistent' if np.sign(main) == exp else 'opposite'}; {agree}/{len(g)} settings consistent"


def add_holm(long: pd.DataFrame) -> pd.DataFrame:
    """5.8: Holm over the 12 roles, T2 main setting, each control set separately."""
    long = long.copy()
    long["p_holm"] = np.nan
    for cs in SETS:
        i = long.index[(long.test == "T2") & (long.setting == "main") & (long.ctrl_set == cs)]
        long.loc[i, "p_holm"] = holm(long.loc[i, "p_boot"].to_numpy())
    return long


def fig_summary(ctx: Ctx, long: pd.DataFrame):
    reps = ctx.cfg["representatives"]
    sets = [s for s in SETTINGS]
    fig, axes = plt.subplots(len(reps), 3, figsize=(13, 8.5), sharey=True)
    for i, role in enumerate(reps):
        for j, test in enumerate(["T1", "T2", "T3"]):
            ax = axes[i, j]
            style(ax, t0=False, presser=False)
            for off, cs, c, mk in [(-0.15, "incl", EVENT_C, "o"), (0.15, "excl", CTRL_C, "s")]:
                d = long[(long.role == role) & (long.test == test) & (long.ctrl_set == cs)].set_index("setting")
                d = d.reindex(sets)
                d.loc["raw_diff", ["est", "lo", "hi"]] = np.nan  # different units / scale, see table
                y = np.arange(len(sets)) + off
                ax.errorbar(d.est, y, xerr=[d.est - d.lo, d.hi - d.est], fmt=mk, color=c, markersize=4, capsize=2,
                            linestyle="none", label=cs)
            if test != "T3":
                ax.axvline(0, color=MUTED, linewidth=0.7)
            ax.set_yticks(range(len(sets)))
            ax.set_yticklabels(sets, fontsize=7.5)
            ax.invert_yaxis() if j == 0 and i == 0 else None
            ax.set_title(f"{role} · {test}" + {"T1": " withdrawal (log points)", "T2": " early, level (log points)",
                                               "T3": " half-life (min)"}[test], fontsize=9, color=INK, loc="left")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("RQ1 pre-specified tests under each robustness setting (one change at a time; raw_diff in the table)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(fig_path(ctx.cfg, "robust_rq1"), dpi=120, facecolor=SURFACE)
    plt.close(fig)


# ---- 5.5 appendix ---------------------------------------------------------------------------------------
APPX_EVENTS = ["FOMC_20170614", "FOMC_20220615"]


def fig_appendix(ctx: Ctx):
    f = load_table(ctx.cfg, "mbp_minute", columns=["event_id", "role", "day_type", "date", "min_rel", LEVEL])
    f = f[f.event_id.isin(APPX_EVENTS) & (f.day_type == "event")]
    f = f[~(f.role.isin(TREASURIES) & (f.min_rel > ctx.w["treasury_depth_max"]))]  # same +50 cut (#27)
    f = rebase(f.assign(control_rank=0), LEVEL, ctx.w["baseline"])
    main = rebase(ctx.p, LEVEL, ctx.w["baseline"])
    roles = ["SR3_1", "ZQ0", "ZN", "ES"]
    fig, axes = plt.subplots(1, len(roles), figsize=(14, 3.8))
    for ax, role in zip(axes, roles):
        style(ax)
        for kind, c, lab in [("event", EVENT_C, "34 events, event days"), ("control", CTRL_C, "34 events, control days")]:
            q = main[(main.role == role) & (main.day_type == kind)]
            m = q.groupby(["event_id", "min_rel"])[f"{LEVEL}_bn"].mean().unstack("min_rel")
            mean = m.mean()
            lo, hi = event_bootstrap(m.to_numpy(), ctx.B, ctx.seed)
            ax.plot(mean.index, mean, color=c, linewidth=1.4, label=lab)
            ax.fill_between(mean.index, lo, hi, color=c, alpha=0.12, linewidth=0)
        for eid, ls in zip(APPX_EVENTS, ["-", "--"]):
            q = f[(f.event_id == eid) & (f.role == role)].sort_values("min_rel")
            if len(q):
                ax.plot(q.min_rel, q[f"{LEVEL}_bn"], color=APPX_C, linestyle=ls, linewidth=1.1,
                        label=f"{eid[5:9]}-{eid[9:11]}-{eid[11:]} event day")
        ax.set_title(role, fontsize=9, color=INK)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(-60, 60)
        ax.set_xlabel("minutes from 14:00", fontsize=8, color=MUTED)
    axes[0].set_ylabel("L1 depth / own mean over [-60,-31] (log scale)", fontsize=8, color=MUTED)
    axes[2].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.suptitle("Appendix (5.5): 2017-06-14 and 2022-06-15 event days, raw normalised L1 depth (not in any test; "
                 "SR3 did not exist in 2017)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(fig_path(ctx.cfg, "robust_appendix_events"), dpi=120, facecolor=SURFACE)
    plt.close(fig)


# ---- main -------------------------------------------------------------------------------------------
def main() -> None:
    args = parser(__doc__).parse_args()
    cfg = load_cfg(args.config)
    out = cfg["_out_dir"]
    inputs = [out / "panel_minute.parquet", out / "surprise.parquet", cfg["_table_dir"] / "surprise_post_ret.csv",
              cfg["_features_dir"] / "mbp_minute"]
    outputs = [cfg["_table_dir"] / "robust_long.csv", cfg["_table_dir"] / "robust_summary.csv",
               fig_path(cfg, "robust_rq1"), fig_path(cfg, "robust_appendix_events"),
               cfg["_table_dir"] / "placebo_sr3_far.csv"]

    def fn():
        ctx = Ctx(cfg)
        long = add_holm(pd.DataFrame(rq1_rows(ctx) + rq2_rows(ctx)))
        write_table(cfg, long, "robust_long", floatfmt=".2f")
        write_table(cfg, summary(long), "robust_summary")
        fig_summary(ctx, long)
        fig_appendix(ctx)
        write_table(cfg, far_rows(ctx), "placebo_sr3_far", floatfmt=".2f")
        return {"rows": len(long)}

    params = {"settings": SETTINGS, "far": FAR, "t3": T3_DRAWS, "boot": cfg["bootstrap"], "rq1": cfg["rq1"],
              "windows": cfg["windows"], "sample": cfg["sample"]}
    run_stage(cfg, "robust", params, inputs, outputs, fn, args.force)


if __name__ == "__main__":
    main()
