"""ANALYSIS_PLAN Phase 4: RQ2 pre-announcement order flow (4.1-4.10).

    python -m p116a.rq2 --config analysis.yaml [--force]

Three signal families, side by side (user 2026-11-18):
  trade  trade OFI  = sum(vol_buy - vol_sell) / sum(vol_buy + vol_sell) over the window          (4.1)
  lofi   add/cancel OFI = sum[(n_add_bid - n_cancel_bid) - (n_add_ask - n_cancel_ask)] / sum(n_add + n_cancel) (4.9)
  imb / lr  book imbalance over [-10, -1]: book_imb_L5_tw and ln(bid_depth_L5 / ask_depth_L5)       (4.10a)
Windows (min_rel): OFI main [-20, -1] = [13:40, 14:00); placebos [-60, -41], [-40, -21] (4.5); book windows are
the last 10 minutes of each: [-10, -1], [-50, -41], [-30, -21]. Placebo "ctrl_<set>" = the same main-window
signal averaged over that event's control days (incl: all, K >= 3; excl: non-auction days, K >= 2, §0.5).
Versions: raw = event-day value (identical for both control sets); abn_<set> = event day minus control mean
(book: from abn_minute, i.e. abn_book_imb_L5_tw and abnl_bid - abnl_ask depth).
Outcomes: pc1_post (main, Gate B), pc1, mp1; ret10 = log mid change min_rel -1 -> 9 in bp, own contract and ES.
Expected sign: OFI > 0 (buying / bid build) -> dovish -> pc1_post < 0 and price up (ret > 0).
Per row: OLS + HC1 (t p-value), permutation p (shuffle y, 5000), correlation with event-bootstrap CI, sign 2x2
+ Fisher exact (pairs with a zero dropped) (4.2-4.5).
4.6 cross-asset: trade OFI of ZN / SR3_1 / ZQ0 in the rows above (y includes ret10_ES); lead-lag pooled
regression of ES minute return on 1-5 lagged minute OFI of ZN or SR3_1 over [-40, -1], clustered by event.
4.7 drift: ES, ZN cumulative return [-31 -> -1] by sign(pc1_post) (robust: sign(mp1)), event vs controls.
4.8 power: Fisher-z power for n = 34 / 29 / 25 / 20 and the minimum detectable correlation.
4.10b: [-10, +15] bid / ask L5 depth abnormal (baseline-normalised) by sign(pc1), descriptive.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import (APPX_C, CTRL_C, EVENT_C, INK, MUTED, SURFACE, event_bootstrap, fig_path, load_cfg, parser,
                     run_stage, style, write_table)
from .surprise import post_returns

DAY = ["event_id", "role", "day_type", "control_rank"]
OFI_WIN = {"main": (-20, -1), "pl1": (-60, -41), "pl2": (-40, -21)}
BOOK_WIN = {"main": (-10, -1), "pl1": (-50, -41), "pl2": (-30, -21)}
ROLES = {"trade": ["ES", "ZN", "SR3_1", "ZQ0"], "lofi": ["ES", "ZN", "SR3_1"], "imb": ["ES", "ZN", "SR3_1"],
         "lr": ["ES", "ZN", "SR3_1"]}
YS = ["pc1_post", "pc1", "mp1", "ret10_own", "ret10_ES"]
EXPECT = {"pc1_post": -1, "pc1": -1, "mp1": -1, "ret10_own": 1, "ret10_ES": 1}
N_PERM = 5000
LEADLAG = {"win": (-40, -1), "lags": 5, "sources": ["ZN", "SR3_1"]}
DRIFT = (-31, -1)
SETS = (("incl", "-"), ("excl", "--"))
HAWK_C, DOVE_C = CTRL_C, EVENT_C


# ---- statistics (unit-tested) -------------------------------------------------------------------------
def _ratio(num, den):
    if np.isscalar(den):
        return float(num / den) if den > 0 else np.nan
    return num / den.where(den > 0)


def _wsum(m, win, cols, keys):
    w = m[m.min_rel.between(*win)]
    return w[cols].sum() if not keys else w.groupby(keys)[cols].sum()


def trade_ofi(m: pd.DataFrame, win, keys=None):
    s = _wsum(m, win, ["vol_buy", "vol_sell"], keys)
    return _ratio(s.vol_buy - s.vol_sell, s.vol_buy + s.vol_sell)


def lofi_count(m: pd.DataFrame, win, keys=None):
    s = _wsum(m, win, ["n_add_bid", "n_cancel_bid", "n_add_ask", "n_cancel_ask", "n_add", "n_cancel"], keys)
    return _ratio((s.n_add_bid - s.n_cancel_bid) - (s.n_add_ask - s.n_cancel_ask), s.n_add + s.n_cancel)


def t_p(t: float, df: int) -> float:
    """Two-sided Student-t p-value (numerical integration of the density; no scipy in the env)."""
    t = abs(float(t))
    if not np.isfinite(t):
        return np.nan
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    u = np.linspace(0, t, 4001)
    f = c * (1 + u ** 2 / df) ** (-(df + 1) / 2)
    return float(max(0.0, 1 - 2 * np.trapezoid(f, u)))


def _pair(y, x):
    y, x = np.asarray(y, float), np.asarray(x, float)
    ok = np.isfinite(y) & np.isfinite(x)
    return y[ok], x[ok]


def ols_hc1(y, x) -> dict:
    y, x = _pair(y, x)
    n = len(y)
    if n < 3 or np.std(x) == 0:
        return {"n": n, "beta": np.nan, "se": np.nan, "t": np.nan, "p_hc1": np.nan}
    X = np.column_stack([np.ones(n), x])
    xtx = np.linalg.inv(X.T @ X)
    b = xtx @ X.T @ y
    e = y - X @ b
    v = xtx @ (X.T * e ** 2) @ X @ xtx * n / (n - 2)
    se = math.sqrt(v[1, 1])
    t = float(b[1] / se) if se > 0 else np.nan
    return {"n": n, "beta": float(b[1]), "se": se, "t": t, "p_hc1": t_p(t, n - 2)}


def perm_p(y, x, n: int, seed: int) -> float:
    y, x = _pair(y, x)
    if len(y) < 5:
        return np.nan
    rng = np.random.default_rng(seed)
    xs = (x - x.mean()) / x.std()
    ys = (y - y.mean()) / y.std()
    obs = abs(np.mean(xs * ys))
    perm = rng.permuted(np.tile(ys, (n, 1)), axis=1)
    return float((1 + np.sum(np.abs(perm @ xs / len(xs)) >= obs - 1e-12)) / (n + 1))


def fisher_exact(t) -> float:
    (a, b), (c, d) = t
    r1, c1, N = a + b, a + c, a + b + c + d
    if N == 0:
        return np.nan
    den = math.comb(N, r1)
    p = {k: math.comb(c1, k) * math.comb(N - c1, r1 - k) / den for k in range(max(0, r1 + c1 - N), min(r1, c1) + 1)}
    return float(min(1.0, sum(v for v in p.values() if v <= p[a] * (1 + 1e-7))))


def sign_table(x, y) -> np.ndarray:
    y, x = _pair(y, x)
    ok = (x != 0) & (y != 0)
    x, y = x[ok], y[ok]
    return np.array([[np.sum((x > 0) & (y > 0)), np.sum((x > 0) & (y < 0))],
                     [np.sum((x < 0) & (y > 0)), np.sum((x < 0) & (y < 0))]])


def ols_cluster(y, X, groups) -> dict:
    """OLS with a constant; CR1 cluster-robust covariance. Returns slopes (no constant), their se and vcov."""
    y, X, g = np.asarray(y, float), np.asarray(X, float), np.asarray(groups)
    if X.ndim == 1:
        X = X[:, None]
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, g = y[ok], X[ok], g[ok]
    n = len(y)
    Z = np.column_stack([np.ones(n), X])
    k = Z.shape[1]
    zz = np.linalg.inv(Z.T @ Z)
    b = zz @ Z.T @ y
    e = y - Z @ b
    G = np.unique(g)
    meat = np.zeros((k, k))
    for gg in G:
        s = Z[g == gg].T @ e[g == gg]
        meat += np.outer(s, s)
    v = zz @ meat @ zz * len(G) / (len(G) - 1) * (n - 1) / (n - k)
    return {"beta": b[1:], "se": np.sqrt(np.diag(v))[1:], "vcov": v[1:, 1:], "n": n, "clusters": len(G)}


def power_rho(rho: float, n: int, alpha: float = 0.05) -> float:
    z = NormalDist().inv_cdf(1 - alpha / 2)
    return NormalDist().cdf(abs(math.atanh(rho)) * math.sqrt(n - 3) - z)


def min_detectable_rho(n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    nd = NormalDist()
    return math.tanh((nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)) / math.sqrt(n - 3))


def boot_corr_ci(y, x, n: int, seed: int):
    y, x = _pair(y, x)
    if len(y) < 5:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    yy, xx = y[idx], x[idx]
    yy = yy - yy.mean(axis=1, keepdims=True)
    xx = xx - xx.mean(axis=1, keepdims=True)
    with np.errstate(all="ignore"):
        r = (yy * xx).sum(1) / np.sqrt((yy ** 2).sum(1) * (xx ** 2).sum(1))
    r = r[np.isfinite(r)]
    return float(np.corrcoef(y, x)[0, 1]), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


# ---- data ------------------------------------------------------------------------------------------------
PANEL_COLS = DAY + ["min_rel", "sample", "date", "auction_1pm", "vol_buy", "vol_sell", "n_add_bid", "n_cancel_bid",
                    "n_add_ask", "n_cancel_ask", "n_add", "n_cancel", "book_imb_L5_tw", "ln_bid_depth_L5_tw",
                    "ln_ask_depth_L5_tw", "mid_eom", "ffilled"]


class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        out = cfg["_out_dir"]
        roles = sorted(set(sum(ROLES.values(), [])))
        p = pd.read_parquet(out / "panel_minute.parquet", columns=PANEL_COLS)
        self.p = p[p.role.isin(roles) & (p["sample"] == "main")].copy()
        a = pd.read_parquet(out / "abn_minute.parquet",
                            columns=["event_id", "role", "min_rel", "sample", "ctrl_set", "abn_book_imb_L5_tw",
                                     "abnl_bid_depth_L5_tw", "abnl_ask_depth_L5_tw", "abnl_bid_depth_L5_tw_bn",
                                     "abnl_ask_depth_L5_tw_bn"])
        self.abn = a[a.role.isin(roles) & (a["sample"] == "main")].copy()
        su = pd.read_parquet(out / "surprise.parquet")
        self.su = su[su["sample"] == "main"].set_index("event_id")[["date", "pc1_post", "pc1", "mp1"]]
        self.events = self.su.index.tolist()
        b = cfg["bootstrap"]
        self.B, self.seed = b["n"], b["seed"]
        self.kmin = {"incl": cfg["sample"]["min_controls"], "excl": cfg["sample"]["min_controls_excl"]}
        self.days = self.day_table()

    def day_table(self) -> pd.DataFrame:
        """One row per (event, role, day): every signal in every window, and the [0, +10] return."""
        p, k = self.p, DAY
        d = p.drop_duplicates(k)[k + ["auction_1pm"]].set_index(k)
        for w, win in OFI_WIN.items():
            d[f"trade_{w}"] = trade_ofi(p, win, k)
            d[f"lofi_{w}"] = lofi_count(p, win, k)
        q = p.assign(lr=p.ln_bid_depth_L5_tw - p.ln_ask_depth_L5_tw)
        for w, win in BOOK_WIN.items():
            g = q[q.min_rel.between(*win)].groupby(k)
            d[f"imb_{w}"] = g.book_imb_L5_tw.mean()
            d[f"lr_{w}"] = g.lr.mean()
        r = [{**dict(zip(k, key)), **post_returns(gg, 1.0, {"10": 9})} for key, gg in
             p[p.min_rel.isin([-1, 9])].groupby(k)]
        d["ret10"] = pd.DataFrame(r).set_index(k).ret_10_bp
        dr = [{**dict(zip(k, key)), "drift": _logret(gg, *DRIFT)} for key, gg in p[p.min_rel.isin(DRIFT)].groupby(k)]
        d["drift"] = pd.DataFrame(dr).set_index(k).drift
        return d.reset_index()

    def ctrl_mean(self, col, cs) -> pd.DataFrame:
        """events x roles: mean of `col` over that event's control days in set cs (NaN if K below the rule)."""
        c = self.days[self.days.day_type == "control"]
        if cs == "excl":
            c = c[c.auction_1pm == 0]
        g = c.groupby(["event_id", "role"])[col]
        m = g.mean().where(g.count() >= self.kmin[cs])
        return m.unstack("role").reindex(self.events)

    def event(self, col) -> pd.DataFrame:
        e = self.days[self.days.day_type == "event"]
        return e.pivot(index="event_id", columns="role", values=col).reindex(self.events)

    def abn_book(self, fam, w, cs) -> pd.DataFrame:
        a = self.abn[(self.abn.ctrl_set == cs) & self.abn.min_rel.between(*BOOK_WIN[w])]
        v = a.abn_book_imb_L5_tw if fam == "imb" else (a.abnl_bid_depth_L5_tw - a.abnl_ask_depth_L5_tw)
        return a.assign(v=v).groupby(["event_id", "role"]).v.mean().unstack("role").reindex(self.events)


def _logret(g, a, b):
    s = g.set_index("min_rel")
    if s.ffilled.get(a, 1) or s.ffilled.get(b, 1):
        return np.nan
    return float(np.log(s.mid_eom.get(b, np.nan) / s.mid_eom.get(a, np.nan)) * 1e4)


# ---- 4.2-4.5, 4.9, 4.10a ----------------------------------------------------------------------------------
def signals(ctx: Ctx):
    """Yield (family, role, version, window, x: Series over events, y-source) for every test row."""
    for fam, roles in ROLES.items():
        for w in OFI_WIN:
            ev = ctx.event(f"{fam}_{w}")
            for role in roles:
                yield fam, role, "raw", w, ev[role], "event"
            for cs, _ in SETS:
                ab = (ev - ctx.ctrl_mean(f"{fam}_{w}", cs)) if fam in ("trade", "lofi") else ctx.abn_book(fam, w, cs)
                for role in roles:
                    yield fam, role, f"abn_{cs}", w, ab.get(role), "event"
        for cs, _ in SETS:
            cm = ctx.ctrl_mean(f"{fam}_main", cs)
            for role in roles:
                yield fam, role, "raw", f"ctrl_{cs}", cm[role], cs


def outcomes(ctx: Ctx, role, src) -> dict:
    if src == "event":
        r = ctx.event("ret10")
    else:
        r = ctx.ctrl_mean("ret10", src)
    out = {y: ctx.su[y] for y in ("pc1_post", "pc1", "mp1")}
    out["ret10_own"], out["ret10_ES"] = r[role], r["ES"]
    return out


def is_spec(fam, role, version, w, y):
    if w != "main":
        return False
    if fam == "trade":
        return role == "ES" and version == "raw" and y in ("pc1_post", "ret10_ES")
    if fam == "lofi":
        return version == "raw" and y in ("pc1_post", "ret10_own")
    return version.startswith("abn") and y == "pc1_post"


def tests_table(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for i, (fam, role, ver, w, x, src) in enumerate(signals(ctx)):
        if x is None:
            continue
        ys = outcomes(ctx, role, src)
        for y in YS:
            if y == "ret10_own" and role == "ES":
                continue  # same as ret10_ES
            if fam != "trade" and y == "ret10_ES" and role != "ES":
                continue  # cross-asset (4.6) only for trade OFI
            yv = ys[y].reindex(ctx.events).to_numpy()
            xv = x.reindex(ctx.events).to_numpy()
            h = ols_hc1(yv, xv)
            r, lo, hi = boot_corr_ci(yv, xv, ctx.B, ctx.seed)
            st = sign_table(xv, yv)
            concord = (st[0, 0] + st[1, 1]) if EXPECT[y] > 0 else (st[0, 1] + st[1, 0])
            rows.append({"family": fam, "role": role, "version": ver, "window": w, "y": y,
                         "spec": is_spec(fam, role, ver, w, y), "expected": "+" if EXPECT[y] > 0 else "-", **h,
                         "p_perm": perm_p(yv, xv, N_PERM, ctx.seed), "r": r, "r_lo": lo, "r_hi": hi,
                         "pp": st[0, 0], "pn": st[0, 1], "np": st[1, 0], "nn": st[1, 1],
                         "p_fisher": fisher_exact(st), "share_expected": concord / max(st.sum(), 1)})
    return pd.DataFrame(rows)


def summary_table(t: pd.DataFrame) -> pd.DataFrame:
    """Report view: main version per family (trade/lofi raw, book abnormal), y = pc1_post and own return,
    main window vs the two time placebos and the control-day placebo."""
    keep = ((t.family.isin(["trade", "lofi"]) & (t.version == "raw"))
            | (t.family.isin(["imb", "lr"]) & t.version.str.startswith("abn"))
            | (t.family.isin(["imb", "lr"]) & t.window.str.startswith("ctrl")))
    s = t[keep & t.y.isin(["pc1_post", "ret10_own", "ret10_ES"])].copy()
    s = s[~((s.y == "ret10_ES") & (s.role != "ES"))]
    s["y"] = s.y.replace({"ret10_ES": "ret10_own"})
    s["cell"] = s.apply(lambda r: f"{r.r:+.2f} [{r.r_lo:+.2f}, {r.r_hi:+.2f}] p={r.p_perm:.2f} (n={r.n})", axis=1)
    return s[["family", "role", "version", "y", "window", "cell"]].sort_values(["family", "role", "version", "y"])


# ---- figures -----------------------------------------------------------------------------------------
FAM_LABEL = {"trade": "Trade OFI", "lofi": "Add/cancel OFI", "imb": "Book imbalance L5", "lr": "ln(bid/ask depth L5)"}
WIN_STYLE = {"main": (EVENT_C, "o", "[13:40,14:00)"), "pl1": (APPX_C, "s", "placebo [13:00,13:20)"),
             "pl2": ("#a3a29d", "D", "placebo [13:20,13:40)"), "ctrl_incl": (CTRL_C, "^", "control days incl"),
             "ctrl_excl": (CTRL_C, "v", "control days excl")}


def save(fig, cfg, name):
    fig.savefig(fig_path(cfg, name), dpi=120, facecolor=SURFACE)
    plt.close(fig)


def _plain(ax):
    style(ax, t0=False, presser=False)


def fig_forest(ctx: Ctx, t: pd.DataFrame):
    rows = [(f, r, v) for f in ROLES for r in ROLES[f]
            for v in (["raw"] if f in ("trade", "lofi") else ["abn_incl", "abn_excl"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.32 * len(rows) + 1.8), sharey=True)
    for ax, y in zip(axes, ["pc1_post", "ret10_own"]):
        _plain(ax)
        for i, (f, r, v) in enumerate(rows):
            yy = "ret10_ES" if (y == "ret10_own" and r == "ES") else y
            d = t[(t.family == f) & (t.role == r) & (t.y == yy)
                  & ((t.version == v) | (t.window.str.startswith("ctrl") & (t.version == "raw")))]
            for j, (w, (c, mk, lab)) in enumerate(WIN_STYLE.items()):
                q = d[d.window == w]
                if q.empty or f == "trade" and r == "ZQ0" and y == "ret10_own":
                    continue
                q = q.iloc[0]
                yy_ = i + (j - 2) * 0.14
                ax.plot([q.r_lo, q.r_hi], [yy_, yy_], color=c, linewidth=1.2 if w == "main" else 0.8)
                ax.plot(q.r, yy_, marker=mk, color=c, markersize=5 if w == "main" else 3.5,
                        markerfacecolor=c if w == "main" else SURFACE, label=lab if i == 0 else None)
        ax.axvline(0, color=MUTED, linewidth=0.7)
        ax.set_xlim(-1, 1)
        ax.set_title(f"y = {'pc1_post (expected < 0)' if y == 'pc1_post' else 'own [0,+10] return (expected > 0)'}",
                     fontsize=9, color=INK)
        ax.set_xlabel("correlation with the signal (95% event bootstrap)", fontsize=8, color=MUTED)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{FAM_LABEL[f]} · {r}" + ("" if v == "raw" else f" · {v}") for f, r, v in rows], fontsize=7)
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.55, 0.025))
    fig.suptitle("RQ2: pre-statement order flow vs surprise and post-statement return (n = 34 events)",
                 fontsize=10, color=INK)
    fig.text(0.01, 0.005, "Control-day placebo rows use the control-day mean signal; for the return panel the "
             "y is the control-day mean return of the same set.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    save(fig, ctx.cfg, "rq2_forest")


def fig_scatter(ctx: Ctx, t: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
    ret = ctx.event("ret10")["ES"]
    for i, fam in enumerate(["trade", "lofi"]):
        x = ctx.event(f"{fam}_main")["ES"]
        for j, (y, yv, lab) in enumerate([("pc1_post", ctx.su.pc1_post, "pc1_post (sd)"),
                                           ("ret10_ES", ret, "ES return [0,+10] (bp)")]):
            ax = axes[i, j]
            _plain(ax)
            ax.scatter(x, yv.reindex(ctx.events), s=18, color=EVENT_C, alpha=0.8, edgecolor=SURFACE, linewidth=0.5)
            yy, xx = _pair(yv.reindex(ctx.events), x)
            if len(xx) > 4:
                b = np.polyfit(xx, yy, 1)
                g = np.linspace(xx.min(), xx.max(), 10)
                ax.plot(g, np.polyval(b, g), color=MUTED, linewidth=1)
            q = t[(t.family == fam) & (t.role == "ES") & (t.version == "raw") & (t.window == "main") & (t.y == y)].iloc[0]
            ax.set_title(f"{FAM_LABEL[fam]}: r = {q.r:+.2f}, perm p = {q.p_perm:.2f}, n = {q.n}", fontsize=9,
                         color=INK)
            ax.set_xlabel(f"ES {FAM_LABEL[fam]} [13:40,14:00)", fontsize=8, color=MUTED)
            ax.set_ylabel(lab, fontsize=8, color=MUTED)
            ax.axhline(0, color=MUTED, linewidth=0.5)
            ax.axvline(0, color=MUTED, linewidth=0.5)
    fig.suptitle("ES pre-statement order flow (event days, raw)", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, ctx.cfg, "rq2_scatter")


# ---- 4.6 lead-lag ------------------------------------------------------------------------------------
def minute_ofi(p: pd.DataFrame) -> pd.Series:
    den = p.vol_buy + p.vol_sell
    return ((p.vol_buy - p.vol_sell) / den.where(den > 0)).fillna(0.0)


def leadlag(ctx: Ctx) -> pd.DataFrame:
    p = ctx.p.assign(ofi=minute_ofi(ctx.p)).sort_values(DAY + ["min_rel"])
    p["ret"] = p.groupby(DAY).mid_eom.transform(lambda s: np.log(s).diff() * 1e4)
    bad = p.ffilled.astype(bool) | p.groupby(DAY).ffilled.shift(1).fillna(1).astype(bool)
    p.loc[bad, "ret"] = np.nan
    key = ["event_id", "day_type", "control_rank", "min_rel"]
    es = p[p.role == "ES"][key + ["ret", "auction_1pm"]]
    rows = []
    L = LEADLAG["lags"]
    for src in LEADLAG["sources"]:
        s = p[p.role == src][key + ["ofi"]].sort_values(key)
        lag = s.copy()
        for l in range(1, L + 1):
            lag[f"l{l}"] = s.groupby(["event_id", "day_type", "control_rank"]).ofi.shift(l)
        d = es.merge(lag.drop(columns="ofi"), on=key)
        d = d[d.min_rel.between(*LEADLAG["win"])]
        for name, sub in [("event", d[d.day_type == "event"]), ("ctrl_incl", d[d.day_type == "control"]),
                          ("ctrl_excl", d[(d.day_type == "control") & (d.auction_1pm == 0)])]:
            X = sub[[f"l{l}" for l in range(1, L + 1)]].to_numpy()
            r = ols_cluster(sub.ret.to_numpy(), X, sub.event_id.to_numpy())
            one = np.ones(L)
            ssum, sse = float(one @ r["beta"]), float(math.sqrt(one @ r["vcov"] @ one))
            for l in range(L):
                rows.append({"source": src, "days": name, "lag": l + 1, "beta_bp": r["beta"][l], "se": r["se"][l],
                             "t": r["beta"][l] / r["se"][l], "p": t_p(r["beta"][l] / r["se"][l], r["clusters"] - 1),
                             "n_obs": r["n"], "clusters": r["clusters"]})
            rows.append({"source": src, "days": name, "lag": "sum", "beta_bp": ssum, "se": sse, "t": ssum / sse,
                         "p": t_p(ssum / sse, r["clusters"] - 1), "n_obs": r["n"], "clusters": r["clusters"]})
    return pd.DataFrame(rows)


def fig_leadlag(ctx: Ctx, ll: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    cols = {"event": (EVENT_C, "-"), "ctrl_incl": (CTRL_C, "-"), "ctrl_excl": (CTRL_C, "--")}
    for ax, src in zip(axes, LEADLAG["sources"]):
        _plain(ax)
        for k, (name, (c, ls)) in enumerate(cols.items()):
            d = ll[(ll.source == src) & (ll.days == name) & (ll.lag != "sum")]
            x = d.lag.astype(int) + (k - 1) * 0.12
            ax.errorbar(x, d.beta_bp, yerr=1.96 * d.se, color=c, linestyle=ls, marker="o", markersize=3.5,
                        linewidth=1, capsize=2, label=name.replace("ctrl_", "control days ").replace("event", "event days"))
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.set_title(f"ES minute return on lagged {src} trade OFI, [13:20,14:00)", fontsize=9, color=INK)
        ax.set_xlabel("lag (minutes)", fontsize=8, color=MUTED)
    axes[0].set_ylabel("bp per unit OFI (95% CI, cluster by event)", fontsize=8, color=MUTED)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, ctx.cfg, "rq2_leadlag")


# ---- 4.7 drift -------------------------------------------------------------------------------------------
def drift_table(ctx: Ctx) -> pd.DataFrame:
    ev = ctx.event("drift")
    rows = []
    for grp_by in ["pc1_post", "mp1"]:
        sgn = np.sign(ctx.su[grp_by])
        for role in ["ES", "ZN"]:
            vals = {"event": ev[role], "ctrl_incl": ctx.ctrl_mean("drift", "incl")[role],
                    "ctrl_excl": ctx.ctrl_mean("drift", "excl")[role]}
            for days, v in vals.items():
                h, d = v[sgn > 0].dropna(), v[sgn < 0].dropna()
                m_h, lo_h, hi_h = _boot(h, ctx)
                m_d, lo_d, hi_d = _boot(d, ctx)
                dl, dh = _boot_diff(h, d, ctx)
                rows.append({"group_by": grp_by, "role": role, "days": days, "n_hawk": len(h), "hawk_bp": m_h,
                             "hawk_lo": lo_h, "hawk_hi": hi_h, "n_dove": len(d), "dove_bp": m_d, "dove_lo": lo_d,
                             "dove_hi": hi_d, "diff_bp": m_h - m_d, "diff_lo": dl, "diff_hi": dh})
    for role in ["ES", "ZN"]:  # all events pooled: event day minus its control mean (pre-FOMC drift)
        for cs, _ in SETS:
            v = (ev[role] - ctx.ctrl_mean("drift", cs)[role]).dropna()
            m, lo, hi = _boot(v, ctx)
            rows.append({"group_by": "all", "role": role, "days": f"event_minus_ctrl_{cs}", "n_hawk": len(v),
                         "hawk_bp": m, "hawk_lo": lo, "hawk_hi": hi})
    return pd.DataFrame(rows)


def _boot(v, ctx):
    v = np.asarray(v, float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(ctx.seed)
    m = v[rng.integers(0, len(v), (ctx.B, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _boot_diff(a, b, ctx):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(ctx.seed)
    d = a[rng.integers(0, len(a), (ctx.B, len(a)))].mean(1) - b[rng.integers(0, len(b), (ctx.B, len(b)))].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def fig_drift(ctx: Ctx):
    p = ctx.p[ctx.p.role.isin(["ES", "ZN"]) & ctx.p.min_rel.between(DRIFT[0], 10)].copy()
    p.loc[p.ffilled.astype(bool), "mid_eom"] = np.nan
    p["ref"] = p.groupby(DAY).mid_eom.transform(lambda s: s.iloc[0])
    p["cum"] = np.log(p.mid_eom / p.ref) * 1e4
    sgn = np.sign(ctx.su.pc1_post)
    p["grp"] = p.event_id.map(sgn)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    for i, role in enumerate(["ES", "ZN"]):
        q = p[p.role == role]
        for j, kind in enumerate(["event", "control"]):
            ax = axes[i, j]
            style(ax, presser=False)
            for g, c, lab in [(1, HAWK_C, "pc1_post > 0 (hawkish)"), (-1, DOVE_C, "pc1_post < 0 (dovish)")]:
                qq = q[(q.grp == g) & (q.day_type == kind)]
                sets = [("event", "-", qq)] if kind == "event" else [
                    ("incl", "-", qq), ("excl", "--", qq[qq.auction_1pm == 0])]
                for nm, ls, d in sets:
                    if kind == "control":  # same K rule as the abnormal tables
                        k = d.groupby("event_id").control_rank.nunique()
                        d = d[d.event_id.isin(k[k >= ctx.kmin[nm]].index)]
                    per = d.groupby(["event_id", "min_rel"]).cum.mean().unstack("min_rel")  # controls -> event mean
                    m = per.mean()
                    lab2 = f"{lab}, n={len(per)}" + ("" if kind == "event" else f" ({nm})")
                    ax.plot(m.index, m, color=c, linestyle=ls, linewidth=1.5 if ls == "-" else 1.2, label=lab2)
                    if ls == "-":
                        lo, hi = event_bootstrap(per.to_numpy(), ctx.B, ctx.seed)
                        ax.fill_between(m.index, lo, hi, color=c, alpha=0.12, linewidth=0)
            ax.axhline(0, color=MUTED, linewidth=0.6)
            ax.set_title(f"{role}, {kind} days: cumulative return from 13:29", fontsize=9, color=INK)
            ax.set_ylabel("bp", fontsize=8, color=MUTED)
            ax.legend(fontsize=6.5, frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("minutes from 14:00", fontsize=8, color=MUTED)
    fig.suptitle("Pre-announcement drift by sign of the surprise (pc1_post)", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, ctx.cfg, "rq2_drift")


# ---- 4.8 power ------------------------------------------------------------------------------------------
def bht_r(mu: float, sd1: float, sd0: float | None = None, p: float | None = None) -> float:
    """Correlation implied by a sign-adjusted mean order imbalance `mu` (sd `sd1`) on surprise events.
    Surprise events only: r(OI, sign of surprise) = mu / sqrt(mu^2 + sd1^2).
    Diluted over all events, when a share p are surprises and the rest carry no signal (mean 0, sd sd0):
    r(OI, y), y in {-1, 0, +1} = sqrt(p) mu / sqrt((1-p) sd0^2 + p sd1^2 + p mu^2)."""
    if p is None:
        return mu / math.sqrt(mu ** 2 + sd1 ** 2)
    return math.sqrt(p) * mu / math.sqrt((1 - p) * sd0 ** 2 + p * sd1 ** 2 + p * mu ** 2)


# Bernile, Hu & Tang, SSRN 2436272 working paper (May 2014), FOMC, E-mini S&P 500, lockup [-30, 0], 1997-09..2013-06,
# 127 FOMC events, 25 "surprises" (|target - futures-implied| >= 12.5 bp). Table 4 Panel A, sign-adjusted OI in %:
# SUR=1 [-30,0] OIN mean 7.913 sd 11.208, OID mean 9.268 sd 13.538; SUR=0 [-30,0] OIN sd 9.997, OID sd 11.330.
# Table 5 Panel A: SUR coefficient OIN 8.413 (t 3.76), OID 9.476 (t 3.30).
BHT = {"p": 25 / 127, "OIN": (7.913, 11.208, 9.997), "OID": (9.268, 13.538, 11.330)}


def power_table() -> pd.DataFrame:
    rows = []
    for n, what in [(34, "main"), (29, "ZQ incl"), (25, "excl non-ZQ"), (20, "ZQ excl")]:
        rows.append({"n": n, "sample": what, "mdr_80": min_detectable_rho(n),
                     **{f"power_r{int(r * 10):02d}": power_rho(r, n) for r in (0.2, 0.3, 0.4, 0.5)}})
    return pd.DataFrame(rows)


def bht_table() -> pd.DataFrame:
    """4.8 / 5.9: BHT effect sizes as correlations, and the power they would give at our n."""
    rows = []
    for m, (mu, s1, s0) in [(k, BHT[k]) for k in ("OIN", "OID")]:
        for what, r in [("surprise events only (|surprise| >= 12.5 bp)", bht_r(mu, s1)),
                        ("diluted over all 127 events", bht_r(mu, s1, s0, BHT["p"]))]:
            rows.append({"bht_measure": m, "basis": what, "r": r, "power_n34": power_rho(r, 34),
                         "power_n25": power_rho(r, 25), "our_mdr_n34": min_detectable_rho(34)})
    return pd.DataFrame(rows)


# ---- 4.10b ----------------------------------------------------------------------------------------------
def fig_book_sides(ctx: Ctx):
    a = ctx.abn[ctx.abn.min_rel.between(-10, 15)]
    sgn = np.sign(ctx.su.pc1)
    fig, axes = plt.subplots(3, 2, figsize=(10, 8.5), sharex=True)
    for i, role in enumerate(["ES", "ZN", "SR3_1"]):
        for j, (g, lab) in enumerate([(1, "pc1 > 0 (hawkish)"), (-1, "pc1 < 0 (dovish)")]):
            ax = axes[i, j]
            style(ax, presser=False)
            ax.axvspan(0, 10, color="#f1f0ec", zorder=0)
            ev = sgn[sgn == g].index
            for side, c in [("bid", EVENT_C), ("ask", CTRL_C)]:
                for cs, ls in SETS:
                    d = a[(a.role == role) & (a.ctrl_set == cs) & a.event_id.isin(ev)]
                    m = d.pivot(index="event_id", columns="min_rel", values=f"abnl_{side}_depth_L5_tw_bn").dropna(how="all") * 100
                    if m.empty:
                        continue
                    mean = m.mean()
                    ax.plot(mean.index, mean, color=c, linestyle=ls, linewidth=1.5 if cs == "incl" else 1.2,
                            label=f"{side} L5, {cs} (n={len(m)})")
                    if cs == "incl":
                        lo, hi = event_bootstrap(m.to_numpy(), ctx.B, ctx.seed)
                        ax.fill_between(mean.index, lo, hi, color=c, alpha=0.12, linewidth=0)
            ax.axhline(0, color=MUTED, linewidth=0.6)
            ax.set_title(f"{role}, {lab}", fontsize=9, color=INK)
            ax.set_ylabel("log points vs controls", fontsize=8, color=MUTED)
            if i == 0:
                ax.legend(fontsize=6.5, frameon=False, ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("minutes from 14:00 (shaded: [0,+10])", fontsize=8, color=MUTED)
    fig.suptitle("Bid vs ask L5 depth after the statement, by surprise sign (baseline-normalised abnormal; "
                 "descriptive)", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, ctx.cfg, "rq2_book_sides")


# ---- main -------------------------------------------------------------------------------------------
def main() -> None:
    args = parser(__doc__).parse_args()
    cfg = load_cfg(args.config)
    out = cfg["_out_dir"]
    tabs = ["rq2_tests", "rq2_summary", "rq2_signals", "rq2_leadlag", "rq2_drift", "rq2_power", "rq2_power_bht"]
    figs = ["rq2_forest", "rq2_scatter", "rq2_leadlag", "rq2_drift", "rq2_book_sides"]
    inputs = [out / "panel_minute.parquet", out / "abn_minute.parquet", out / "surprise.parquet"]
    outputs = [cfg["_table_dir"] / f"{t}.csv" for t in tabs] + [fig_path(cfg, f) for f in figs]

    def fn():
        ctx = Ctx(cfg)
        t = tests_table(ctx)
        write_table(cfg, t, "rq2_tests", floatfmt=".3f")
        write_table(cfg, summary_table(t), "rq2_summary")
        e = ctx.days[ctx.days.day_type == "event"].drop(columns=["day_type", "control_rank", "auction_1pm"])
        write_table(cfg, e.merge(ctx.su.reset_index(), on="event_id"), "rq2_signals", floatfmt=".4f")
        fig_forest(ctx, t)
        fig_scatter(ctx, t)
        ll = leadlag(ctx)
        write_table(cfg, ll, "rq2_leadlag", floatfmt=".3f")
        fig_leadlag(ctx, ll)
        write_table(cfg, drift_table(ctx), "rq2_drift", floatfmt=".2f")
        fig_drift(ctx)
        write_table(cfg, power_table(), "rq2_power", floatfmt=".3f")
        write_table(cfg, bht_table(), "rq2_power_bht", floatfmt=".3f")
        fig_book_sides(ctx)
        return {"test_rows": len(t), "tables": len(tabs), "figures": len(figs)}

    params = {"ofi": OFI_WIN, "book": BOOK_WIN, "roles": ROLES, "ys": YS, "perm": N_PERM, "ll": LEADLAG,
              "drift": DRIFT, "boot": cfg["bootstrap"], "sample": cfg["sample"]}
    run_stage(cfg, "rq2", params, inputs, outputs, fn, args.force)


if __name__ == "__main__":
    main()
