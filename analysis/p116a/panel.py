"""ANALYSIS_PLAN 1.1: long panels with every §0.2 rule applied.

    python -m p116a.panel --config analysis.yaml [--force]

Outputs (data/analysis/):
  panel_minute.parquet  keys event_id, role, day_type, control_rank (0 = event day), min_rel
  panel_second.parquet  keys event_id, role, day_type, control_rank, sec_rel
  sample column: main (34 events 2022-07-27 .. 2026-09-16) / appendix (2017-06-14).

Rules (§0.2):
  1 `<depth>_bn` = depth / mean(depth over min_rel [-60, -31]) of the same (day, role); seconds use the
    minute baseline of the same (day, role).
  2 `car_x` = (n_cancel - n_cancel_fillrel) / n_add; car_x, cancel_add_ratio(_qty), fleeting_share_* NaN
    when n_add < 20.
  3 `ln_<depth>` = log depth (NaN for depth <= 0); used for ZQ0/ZQ1 everywhere.
  4 `*_eom` / `mid_eos` forward-filled within (day, role); `ffilled` = 1 where any was filled.
  5 treasuries: depth columns NaN for min_rel > 50 (#27). The 13:00 auction window is applied in
    `abnormal` (only abnormal values are blanked, levels kept).
  6 `spread_x_tw` = max(spread_ticks_tw - 1, 0).
  7 `nt_flag` = sec_nontrading > 0 (minute) / nontrading_flag (second).
`auction_1pm` = 13:00 ET Note/Bond auction that day (1.8; -1 if calendar missing).
Derived extras: `volume`, `act_ratio` = (n_add + n_cancel + n_modify) / n_updates (3.7),
`conc_L1_L10` = depth_L1_tw / depth_L10_tw (3.3), `mtt` = n_updates / n_trades (3.9).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import TREASURIES, load_cfg, load_table, meta, parser, run_stage

DAY_KEYS = ["event_id", "role", "day_type", "control_rank"]
JOIN = ["date", "day_type", "event_id", "role", "raw_symbol", "instrument_id", "min_rel"]
DEPTH_TW = ["depth_L1_tw", "depth_L5_tw", "depth_L10_tw", "bid_depth_L5_tw", "ask_depth_L5_tw"]
DEPTH_EOM = ["depth_L1_eom", "depth_L5_eom", "depth_L10_eom"]
EOM = ["mid_eom", "spread_ticks_eom"] + DEPTH_EOM
RATIOS = ["cancel_add_ratio", "cancel_add_ratio_qty", "fleeting_share_100ms", "fleeting_share_200ms",
          "fleeting_share_1000ms"]
SEC_DEPTH = ["depth_L1_tw", "depth_L5_tw"]


# ---- rules (pure functions, unit-tested) ----------------------------------------------------------
def baseline_normalize(df: pd.DataFrame, cols, win) -> pd.DataFrame:
    df = df.copy()
    k = df.columns.intersection(DAY_KEYS + ["date"]).tolist()
    inb = df.min_rel.between(*win)
    base = df[inb].groupby(k, dropna=False)[cols].mean().add_suffix("_base")
    df = df.join(base, on=k)
    for c in cols:
        b = df[f"{c}_base"]
        df[f"{c}_bn"] = df[c] / b.where(b > 0)
    return df


def cancel_ratios(df: pd.DataFrame, min_n_add: int) -> pd.DataFrame:
    df = df.copy()
    ok = df.n_add >= min_n_add
    df["car_x"] = ((df.n_cancel - df.n_cancel_fillrel) / df.n_add).where(ok)
    for c in RATIOS:
        if c in df.columns:
            df[c] = df[c].where(ok)
    return df


def log_depth(df: pd.DataFrame, cols) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        v = df[c]
        df[f"ln_{c}"] = np.log(v.where(v > 0))
    return df


def ffill_end_values(df: pd.DataFrame, cols, order: str) -> pd.DataFrame:
    k = [c for c in DAY_KEYS if c in df.columns]
    df = df.sort_values(k + [order]).copy()
    was = df[cols].isna()
    df[cols] = df.groupby(k, sort=False)[cols].ffill()
    df["ffilled"] = (was & df[cols].notna()).any(axis=1).astype("int8")
    return df


def treasury_depth_cut(df: pd.DataFrame, roles, cols, max_min: int) -> pd.DataFrame:
    df = df.copy()
    m = df.role.isin(roles) & (df.min_rel > max_min)
    df.loc[m, [c for c in cols if c in df.columns]] = np.nan
    return df


def spread_excess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["spread_x_tw"] = (df.spread_ticks_tw - 1).clip(lower=0)
    return df


def nontrading_flag(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["nt_flag"] = (df.sec_nontrading.fillna(0) > 0).astype("int8")
    return df


def attach_minute_base(sec: pd.DataFrame, base: pd.DataFrame, cols) -> pd.DataFrame:
    sec = sec.merge(base[DAY_KEYS + [f"{c}_base" for c in cols]], on=DAY_KEYS, how="left")
    for c in cols:
        b = sec[f"{c}_base"]
        sec[f"{c}_bn"] = sec[c] / b.where(b > 0)
    return sec


# ---- assembly ------------------------------------------------------------------------------------
def sample_events(cfg) -> pd.DataFrame:
    ev = meta(cfg, "events.parquet")
    ev["date"] = ev.date.astype(str)
    s = cfg["sample"]
    main = ev.in_sample & ev.date.between(s["main_first"], s["main_last"]) & ~ev.event_id.isin(s["exclude_events"])
    appx = ev.event_id.isin(s["appendix_events"])
    ev["sample"] = np.where(main, "main", np.where(appx, "appendix", None))
    return ev[ev["sample"].notna()].reset_index(drop=True)


def control_ranks(cfg) -> pd.DataFrame:
    c = meta(cfg, "controls.parquet")[["event_id", "role", "control_date", "rank"]]
    return c.assign(date=c.control_date.astype(str)).drop(columns="control_date").rename(columns={"rank": "control_rank"})


def _add_rank(df: pd.DataFrame, ranks: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    df = df[df.event_id.isin(ev.event_id)]
    df = df.merge(ranks, on=["event_id", "role", "date"], how="left")
    df.loc[df.day_type == "event", "control_rank"] = 0
    bad = df.control_rank.isna()
    if bad.any():
        raise ValueError(f"{bad.sum()} control rows without a rank in controls.parquet")
    df["control_rank"] = df.control_rank.astype("int8")
    return df.merge(ev[["event_id", "sample"]], on="event_id")


def add_auction_flag(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """`auction_1pm` = 1 on days with a Note/Bond auction closing 13:00 ET (from p116a.auctions);
    -1 if the calendar has not been built."""
    f = cfg["_out_dir"] / "auction_days.parquet"
    if not f.exists():
        return df.assign(auction_1pm=np.int8(-1))
    a = pd.read_parquet(f)
    days = set(a.loc[a.n_coupon_1pm > 0, "date"].astype(str))
    return df.assign(auction_1pm=df.date.isin(days).astype("int8"))


def build_minute(cfg) -> pd.DataFrame:
    ev, ranks = sample_events(cfg), control_ranks(cfg)
    mbp = load_table(cfg, "mbp_minute")
    mbo = load_table(cfg, "mbo_minute")
    tr = load_table(cfg, "trades_minute")
    df = mbp.merge(mbo, on=JOIN, how="left", validate="1:1").merge(tr, on=JOIN, how="left", validate="1:1")
    df = add_auction_flag(_add_rank(df, ranks, ev), cfg)
    df["volume"] = df[["vol_buy", "vol_sell", "vol_side_none"]].sum(axis=1, min_count=1)
    df["act_ratio"] = (df[["n_add", "n_cancel", "n_modify"]].sum(axis=1, min_count=1)
                       / df.n_updates.where(df.n_updates > 0))
    df["conc_L1_L10"] = df.depth_L1_tw / df.depth_L10_tw.where(df.depth_L10_tw > 0)
    df["mtt"] = df.n_updates / df.n_trades.where(df.n_trades > 0)  # message-to-trade (3.9)
    w, r = cfg["windows"], cfg["rules"]
    df = ffill_end_values(df, EOM, "min_rel")
    df = treasury_depth_cut(df, TREASURIES, DEPTH_TW + DEPTH_EOM + ["conc_L1_L10"], w["treasury_depth_max"])
    df = baseline_normalize(df, DEPTH_TW, tuple(w["baseline"]))
    df = log_depth(df, DEPTH_TW)
    df = cancel_ratios(df, r["min_n_add"])
    df = spread_excess(df)
    df = nontrading_flag(df)
    df = df[df.min_rel.between(*w["minute"])]
    lead = DAY_KEYS + ["min_rel", "sample", "date", "raw_symbol", "instrument_id"]
    return df[lead + [c for c in df.columns if c not in lead]].sort_values(DAY_KEYS + ["min_rel"]).reset_index(drop=True)


def build_second(cfg, minute: pd.DataFrame) -> pd.DataFrame:
    ev, ranks = sample_events(cfg), control_ranks(cfg)
    sec = load_table(cfg, "mbp_second")
    sec = add_auction_flag(_add_rank(sec, ranks, ev), cfg)
    sec = ffill_end_values(sec, ["mid_eos"], "sec_rel")
    base = minute.drop_duplicates(DAY_KEYS)[DAY_KEYS + [f"{c}_base" for c in SEC_DEPTH]]
    sec = attach_minute_base(sec, base, SEC_DEPTH)
    sec = log_depth(sec, SEC_DEPTH)
    sec = spread_excess(sec)
    sec["nt_flag"] = sec.nontrading_flag.fillna(False).astype("int8")
    sec = sec[sec.sec_rel.between(*cfg["windows"]["second"])]
    lead = DAY_KEYS + ["sec_rel", "sample", "date", "raw_symbol", "instrument_id"]
    return sec[lead + [c for c in sec.columns if c not in lead]].sort_values(DAY_KEYS + ["sec_rel"]).reset_index(drop=True)


def main() -> None:
    args = parser(__doc__).parse_args()
    cfg = load_cfg(args.config)
    out = cfg["_out_dir"]
    params = {k: cfg[k] for k in ("sample", "windows", "rules")}
    inputs = [cfg["_features_dir"] / t for t in ("mbp_minute", "mbo_minute", "trades_minute", "mbp_second")]
    inputs += [cfg["_meta_dir"] / "events.parquet", cfg["_meta_dir"] / "controls.parquet",
               cfg["_out_dir"] / "auction_days.parquet"]
    outputs = [out / "panel_minute.parquet", out / "panel_second.parquet"]

    def fn():
        out.mkdir(parents=True, exist_ok=True)
        m = build_minute(cfg)
        m.to_parquet(outputs[0], index=False)
        s = build_second(cfg, m)
        s.to_parquet(outputs[1], index=False)
        return {"minute_rows": len(m), "second_rows": len(s),
                "main_minute_rows": int((m["sample"] == "main").sum())}

    run_stage(cfg, "panel", params, inputs, outputs, fn, args.force)


if __name__ == "__main__":
    main()
