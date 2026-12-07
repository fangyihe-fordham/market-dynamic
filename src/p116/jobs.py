"""Stage `jobs` (specs §4.2, §4.4, §4.5): pin contracts, pick control days, build jobs.

    python -m p116.jobs --config config.yaml [--rule spec|market|market_any] [--dry-run]

--rule (trading-day condition 1 in §4.4; PLAN Open issue #17):
  spec        role has an ohlcv-1h bar in every hour 12-16 ET (specs §4.3, default)
  market      ES and ZN both satisfy the spec rule that day (market-wide calendar);
              no per-role liquidity requirement
  market_any  market rule AND the role has >= 1 hourly bar in 12-16 ET
  default: config controls.trading_day_rule (Gate 2: market)
Condition 2 per role (config controls.control_symbol_mode; Open issues #15/#16):
  same_symbol      control day's mapping == pinned_raw_symbol (specs §4.4, default)
  roll_free        no symbol condition; the control day downloads that day's mapping (ES/NQ)
  pinned_contract  the pinned contract is listed that day; download it (SR3)
--dry-run prints the summary without writing controls/jobs.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from .common import base_parser, load_config, mbo_roles, meta, roles, rpath, to_date, write_parquet
from .symbols import lookup


def exclusion_set(cfg: dict, ev: pd.DataFrame) -> tuple[set, str]:
    f = rpath(cfg, "data/input/exclude_dates.csv")
    stmt = set(ev["date"])
    if f.exists():
        ex = pd.read_csv(f)
        return stmt | {to_date(x) for x in ex["date"]}, f"exclude_dates.csv ({len(ex)} rows)"
    a = cfg["controls"]["approx_exclusions"]
    out = set(stmt)
    for d in stmt:
        for off in (a["minutes_offset_days"], a["beige_book_offset_days"]):
            c = pd.Timestamp(d) + pd.Timedelta(days=off)
            for k in (-1, 0, 1):
                out.add((c + pd.offsets.BDay(k)).date() if k else c.date())
    return out, "approx (+21d minutes, -14d Beige Book, ±1 bday)"


def ok_set(td: pd.DataFrame, rule: str) -> set:
    if rule == "spec":
        return {(r.role, r.date) for r in td.itertuples() if r.ok_1216}
    mkt = td[td.role.isin(["ES", "ZN"]) & td.ok_1216].groupby("date").role.nunique().eq(2)
    mkt = set(mkt[mkt].index)
    if rule == "market":
        return {(r.role, r.date) for r in td.itertuples() if r.date in mkt}
    return {(r.role, r.date) for r in td.itertuples() if r.date in mkt and r.n_hours_1216 >= 1}


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--rule", default=None, choices=["spec", "market", "market_any"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ev = pd.read_parquet(meta(cfg, "events.parquet"))
    sm = pd.read_parquet(meta(cfg, "symbol_map.parquet"))
    td = pd.read_parquet(meta(cfg, "trading_days.parquet"))
    lk = lookup(sm)
    raw_lk = {(raw, d): iid for (_, d), (raw, iid) in lk.items()}
    rule = args.rule or cfg["controls"].get("trading_day_rule", "spec")
    modes = cfg["controls"].get("control_symbol_mode") or {}
    ok = ok_set(td, rule)
    print(f"trading-day rule: {rule}; symbol modes: {modes or 'same_symbol'}")
    excl, excl_src = exclusion_set(cfg, ev)
    print(f"exclusion set: {len(excl)} dates, source = {excl_src}")
    k, lookback = cfg["controls"]["k"], cfg["controls"]["max_lookback_bdays"]

    ctrl_rows, pin_rows = [], []
    for e in ev[ev["in_sample"]].itertuples():
        for role in roles(cfg):
            pin = lk.get((role, e.date))
            if pin is None:
                pin_rows.append({"event_id": e.event_id, "date": e.date, "role": role, "pinned_raw_symbol": None,
                                 "instrument_id": None, "event_ok_1216": False, "n_controls": 0, "note": "no mapping"})
                continue
            mode = modes.get(role, "same_symbol")
            chosen = []
            for i in range(1, lookback + 1):
                d = (pd.Timestamp(e.date) - pd.offsets.BDay(i)).date()
                if (role, d) not in ok or d in excl:
                    continue
                if mode == "same_symbol":
                    m = lk.get((role, d))
                    sym = m if m and m[0] == pin[0] else None
                elif mode == "roll_free":
                    sym = lk.get((role, d))
                elif mode == "pinned_contract":
                    sym = (pin[0], raw_lk[(pin[0], d)]) if (pin[0], d) in raw_lk else None
                else:
                    raise ValueError(f"unknown control_symbol_mode {mode!r} for {role}")
                if sym:
                    chosen.append((d, *sym))
                    if len(chosen) == k:
                        break
            for rank, (d, raw, iid) in enumerate(chosen, 1):
                ctrl_rows.append({"event_id": e.event_id, "role": role, "control_date": d, "rank": rank,
                                  "pinned_raw_symbol": pin[0], "raw_symbol": raw, "instrument_id": iid,
                                  "conflict_note": None})
            pin_rows.append({"event_id": e.event_id, "date": e.date, "role": role, "pinned_raw_symbol": pin[0],
                             "instrument_id": pin[1], "event_ok_1216": (role, e.date) in ok,
                             "n_controls": len(chosen), "note": ""})
    controls = pd.DataFrame(ctrl_rows)
    pins = pd.DataFrame(pin_rows)

    window, fullday = cfg["schemas_window"], cfg["schemas_fullday"]
    mro = set(mbo_roles(cfg))
    jobs = []
    for p in pins[pins["pinned_raw_symbol"].notna()].itertuples():
        days = [(p.date, "event", p.pinned_raw_symbol, p.instrument_id)] + [
            (c.control_date, "control", c.raw_symbol, c.instrument_id) for c in
            controls[(controls.event_id == p.event_id) & (controls.role == p.role)].itertuples()]
        for d, typ, raw, iid in days:
            for s in fullday + window:
                if s == "mbo" and p.role not in mro:
                    continue
                jobs.append({"date": d, "day_type": typ, "event_id": p.event_id, "role": p.role,
                             "raw_symbol": raw, "instrument_id": int(iid), "schema": s})
    jobs = pd.DataFrame(jobs).sort_values(["date", "schema", "role"]).reset_index(drop=True)
    if not args.dry_run:
        write_parquet(controls, meta(cfg, "controls.parquet"))
        write_parquet(pins, meta(cfg, "pins.parquet"))
        write_parquet(jobs, meta(cfg, "jobs.parquet"))

    # ---- summary (PLAN 2.6)
    n_ev = ev["in_sample"].sum()
    short = pins[pins["n_controls"] < k]
    units = jobs[["date", "schema"]].drop_duplicates()
    print(f"\nin-sample events: {n_ev}")
    print(f"(event, role) pairs: {len(pins)}; n_controls < {k}: {len(short)}; no mapping: {(pins.note == 'no mapping').sum()}")
    mapped = pins[pins.pinned_raw_symbol.notna()]
    by_role = mapped.groupby("role", sort=False).agg(
        pairs=("n_controls", "size"), full_k=("n_controls", lambda x: int((x >= k).sum())),
        zero=("n_controls", lambda x: int((x == 0).sum())), mean=("n_controls", "mean"),
        event_ok=("event_ok_1216", "sum"))
    print(by_role.round(2).to_string())
    print(f"event day not ok_1216: {len(pins[~pins.event_ok_1216 & pins.pinned_raw_symbol.notna()])}")
    print(f"unique dates: {jobs.date.nunique()}  units (date×schema): {len(units)}")
    print(units.groupby("schema").size().to_string())
    if len(controls):
        sw = controls[controls.raw_symbol != controls.pinned_raw_symbol]
        print(f"control days on a different contract than the pin (roll_free): {len(sw)} "
              f"{sw.groupby('role').size().to_dict()}")
    for eid in ev[ev.in_sample].sample(3, random_state=1)["event_id"]:
        x = pins[pins.event_id == eid]
        print(f"\n{eid}: " + ", ".join(f"{r.role}={r.pinned_raw_symbol}({r.n_controls})" for r in x.itertuples()))


if __name__ == "__main__":
    main()
