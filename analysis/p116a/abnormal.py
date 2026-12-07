"""ANALYSIS_PLAN 1.2: abnormal values, event day vs mean of its control days.

    python -m p116a.abnormal --config analysis.yaml [--force]

For each (event, role, minute|second) and variable v:
  abn_<v>  = v_event - mean_k v_control_k            (raw difference)
  abnl_<v> = log(v_event) - log(mean_k v_control_k)  (log difference; only for positive variables)
Control mean skips missing control values. `k_used` = number of control days of the (event, role).
Rules: k_used < 3 -> all abnormal NaN (ZQ0/ZQ1 only); ZQ0/ZQ1 depth: abn_ is the log difference too
(§0.2 rule 3); treasuries: min_rel in [-65, -55] -> all abnormal NaN (#23).
Two control sets (Gate A, #40), stacked with `ctrl_set`:
  incl  all control days; treasury [-65, -55] rule as above; K >= sample.min_controls
  excl  only control days without a 13:00 Note/Bond auction (auction_1pm == 0); no treasury
        auction-window rule; K >= sample.min_controls_excl (k_used = non-auction control days)
Outputs data/analysis/abn_minute.parquet, abn_second.parquet. Event-day flags (`nt_flag`, `ffilled`,
`sample`) are carried over.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import TREASURIES, load_cfg, parser, run_stage

DEPTH_LEVEL = ["depth_L1_tw", "depth_L5_tw", "depth_L10_tw", "bid_depth_L5_tw", "ask_depth_L5_tw"]
DEPTH_BN = [f"{c}_bn" for c in DEPTH_LEVEL]
POS_MIN = (DEPTH_LEVEL + DEPTH_BN +
           ["spread_ticks_tw", "car_x", "cancel_add_ratio", "cancel_add_ratio_qty", "fleeting_share_100ms",
            "fleeting_share_200ms", "fleeting_share_1000ms", "cancel_lifetime_med_ms", "n_add", "n_cancel",
            "n_modify", "n_add_best", "n_add_away", "n_cancel_best", "n_cancel_away", "qty_add", "qty_cancel",
            "n_updates", "n_trades", "volume", "rv_1s", "lat_med_us", "lat_p99_us", "act_ratio", "conc_L1_L10", "mtt"])
SIGNED_MIN = ["spread_x_tw", "book_imb_L5_tw", "ofi_trade"]
MIN_VARS = POS_MIN + SIGNED_MIN
SEC_DEPTH = ["depth_L1_tw", "depth_L5_tw"]
POS_SEC = SEC_DEPTH + [f"{c}_bn" for c in SEC_DEPTH] + ["spread_ticks_tw"]
SEC_VARS = POS_SEC + ["spread_x_tw"]
CARRY = ["sample", "nt_flag", "ffilled", "date", "raw_symbol", "auction_1pm"]


def _log(x):
    x = np.asarray(x, dtype=float)
    with np.errstate(all="ignore"):
        return np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)


def abnormal(p: pd.DataFrame, vars, key: str, min_controls: int, log_vars, zq_roles=(), depth_vars=(),
             treasury_roles=(), auction_win=None) -> pd.DataFrame:
    g = ["event_id", "role", key]
    ev = p[p.day_type == "event"]
    ct = p[p.day_type == "control"]
    carry = [c for c in CARRY if c in ev.columns]
    out = ev[g + carry].copy().reset_index(drop=True)
    cm = ct.groupby(g)[list(vars)].mean()
    k = ct.groupby(["event_id", "role"]).control_rank.nunique().rename("k_used")
    out = out.join(k, on=["event_id", "role"])
    out["k_used"] = out.k_used.fillna(0).astype("int8")
    cmv = cm.reindex(pd.MultiIndex.from_frame(out[g]))
    evv = ev[g + list(vars)].set_index(g).reindex(pd.MultiIndex.from_frame(out[g]))
    cols = {}
    zq = out.role.isin(zq_roles).to_numpy()
    for v in vars:
        e, c = evv[v].to_numpy(float), cmv[v].to_numpy(float)
        raw = e - c
        if v in log_vars:
            lg = _log(e) - _log(c)
            cols[f"abnl_{v}"] = lg
            if v in depth_vars:
                raw = np.where(zq, lg, raw)
        cols[f"abn_{v}"] = raw
    out = pd.concat([out, pd.DataFrame(cols)], axis=1)
    acols = list(cols)
    out.loc[out.k_used < min_controls, acols] = np.nan
    if auction_win is not None and len(treasury_roles):
        m = out.role.isin(treasury_roles) & out[key].between(*auction_win)
        out.loc[m, acols] = np.nan
    return out


def abnormal_sets(p: pd.DataFrame, vars, key: str, min_controls: dict, log_vars, zq_roles=(), depth_vars=(),
                  treasury_roles=(), auction_win=None) -> pd.DataFrame:
    """Gate A (#40): two control sets, stacked with `ctrl_set`.
    incl: all control days, §0.2 rule 5 as written (treasury [-65, -55] -> NaN).
    excl: only control days with auction_1pm == 0; no treasury auction-window rule; k_used counts
          non-auction control days."""
    inc = abnormal(p, vars, key, min_controls["incl"], log_vars, zq_roles, depth_vars, treasury_roles, auction_win)
    keep = (p.day_type == "event") | (p.auction_1pm == 0)
    exc = abnormal(p[keep], vars, key, min_controls["excl"], log_vars, zq_roles, depth_vars)
    return pd.concat([inc.assign(ctrl_set="incl"), exc.assign(ctrl_set="excl")], ignore_index=True)


def main() -> None:
    args = parser(__doc__).parse_args()
    cfg = load_cfg(args.config)
    out = cfg["_out_dir"]
    inputs = [out / "panel_minute.parquet", out / "panel_second.parquet"]
    outputs = [out / "abn_minute.parquet", out / "abn_second.parquet"]
    mc = {"incl": cfg["sample"]["min_controls"], "excl": cfg["sample"]["min_controls_excl"]}
    params = {"min_controls": mc, "auction": cfg["windows"]["treasury_auction"],
              "vars": [MIN_VARS, SEC_VARS], "zq": cfg["zq_roles"]}

    def fn():
        zq = cfg["zq_roles"]
        m = pd.read_parquet(inputs[0])
        am = abnormal_sets(m, MIN_VARS, "min_rel", mc, set(POS_MIN), zq, set(DEPTH_LEVEL + DEPTH_BN),
                           TREASURIES, tuple(cfg["windows"]["treasury_auction"]))
        am.to_parquet(outputs[0], index=False)
        s = pd.read_parquet(inputs[1])
        as_ = abnormal_sets(s, SEC_VARS, "sec_rel", mc, set(POS_SEC), zq, set(POS_SEC) - {"spread_ticks_tw"})
        as_.to_parquet(outputs[1], index=False)
        return {"minute_rows": len(am), "second_rows": len(as_)}

    run_stage(cfg, "abnormal", params, inputs, outputs, fn, args.force)


if __name__ == "__main__":
    main()
