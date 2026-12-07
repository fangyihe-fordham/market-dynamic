"""Phase 6 "auction confound" section (Gate A, #40): 13:00 Treasury auction days among the control days.

    python -m p116a.confound --config analysis.yaml [--force]

Figure auction_confound: baseline-normalised L1 depth over [-90, +89] for event days, control days with a 13:00
Note/Bond auction and control days without one (mean over events of the per-event day mean, 95% event bootstrap).
Table incl_excl_diff: every pre-specified RQ1 test (T1, T2, T3; main setting from robust_long), incl vs excl side by
side, their difference, and agreement:
  agree (both significant, same sign) / agree (neither significant) / disagree -> report both, excl is the cleaner
  comparison (Gate A).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import CTRL_C, EVENT_C, INK, MUTED, SURFACE, event_bootstrap, fig_path, load_cfg, parser, run_stage, style, \
    write_table

NOAUC_C = "#1a9a8a"


def agreement(inc: tuple, exc: tuple) -> str:
    """inc / exc = (est, lo, hi). Significance = CI excludes 0."""
    si = inc[1] > 0 or inc[2] < 0
    se = exc[1] > 0 or exc[2] < 0
    if si and se:
        return "agree: both significant" if np.sign(inc[0]) == np.sign(exc[0]) else "disagree: opposite signs"
    if not si and not se:
        return "agree: neither significant"
    return "disagree: only " + ("incl" if si else "excl") + " significant; excl is the cleaner comparison"


def diff_table(long: pd.DataFrame) -> pd.DataFrame:
    m = long[(long.setting == "main") & long.test.isin(["T1", "T2", "T3"])]
    rows = []
    for (test, role), g in m.groupby(["test", "role"]):
        g = g.set_index("ctrl_set")
        if not {"incl", "excl"} <= set(g.index):
            continue
        i, e = g.loc["incl"], g.loc["excl"]
        row = {"test": test, "role": role, "incl": i.est, "incl_lo": i.lo, "incl_hi": i.hi, "n_incl": i.n,
               "excl": e.est, "excl_lo": e.lo, "excl_hi": e.hi, "n_excl": e.n, "excl_minus_incl": e.est - i.est}
        row["agreement"] = ("half-life, no significance test" if test == "T3"
                            else agreement((i.est, i.lo, i.hi), (e.est, e.lo, e.hi)))
        rows.append(row)
    return pd.DataFrame(rows)


def fig(cfg, p: pd.DataFrame, B: int, seed: int):
    reps = cfg["representatives"]
    fig_, axes = plt.subplots(1, len(reps), figsize=(14, 4), sharey=False)
    for ax, role in zip(axes, reps):
        style(ax)
        q = p[p.role == role]
        groups = [("event days (no auction)", EVENT_C, q[q.day_type == "event"]),
                  ("control days with 13:00 auction", CTRL_C, q[(q.day_type == "control") & (q.auction_1pm == 1)]),
                  ("control days without auction", NOAUC_C, q[(q.day_type == "control") & (q.auction_1pm == 0)])]
        for lab, c, d in groups:
            m = d.groupby(["event_id", "min_rel"]).depth_L1_tw_bn.mean().unstack("min_rel")
            mean = m.mean()
            lo, hi = event_bootstrap(m.to_numpy(), B, seed)
            ax.plot(mean.index, mean, color=c, linewidth=1.4, label=f"{lab} (n={len(m)} events)")
            ax.fill_between(mean.index, lo, hi, color=c, alpha=0.13, linewidth=0)
        ax.axvline(-60, color=CTRL_C, linestyle=":", linewidth=1)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(role, fontsize=9, color=INK)
        ax.set_xlabel("minutes from 14:00 (dotted: 13:00)", fontsize=8, color=MUTED)
    axes[0].set_ylabel("L1 depth / own mean over [-60,-31] (log scale)", fontsize=8, color=MUTED)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig_.suptitle("Auction confound: 54% of control days have a 13:00 Treasury Note/Bond auction, no event day does",
                  fontsize=10, color=INK)
    fig_.tight_layout()
    fig_.savefig(fig_path(cfg, "auction_confound"), dpi=120, facecolor=SURFACE)
    plt.close(fig_)


def main() -> None:
    args = parser(__doc__).parse_args()
    cfg = load_cfg(args.config)
    out = cfg["_out_dir"]
    inputs = [out / "panel_minute.parquet", cfg["_table_dir"] / "robust_long.csv"]
    outputs = [cfg["_table_dir"] / "incl_excl_diff.csv", fig_path(cfg, "auction_confound")]

    def fn():
        p = pd.read_parquet(inputs[0], columns=["event_id", "role", "day_type", "min_rel", "sample", "auction_1pm",
                                                "depth_L1_tw_bn"])
        p = p[(p["sample"] == "main") & p.role.isin(cfg["representatives"])]
        fig(cfg, p, cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
        t = diff_table(pd.read_csv(inputs[1]))
        write_table(cfg, t, "incl_excl_diff", floatfmt=".1f")
        return {"rows": len(t), "disagree": int(t.agreement.str.startswith("disagree").sum())}

    run_stage(cfg, "confound", {"boot": cfg["bootstrap"]}, inputs, outputs, fn, args.force)


if __name__ == "__main__":
    main()
