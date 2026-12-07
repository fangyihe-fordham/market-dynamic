"""Stage `symbols` (specs §4.1): continuous -> raw_symbol / instrument_id interval table.

    python -m p116.symbols --config config.yaml

Resolves year by year (keeps each request small), expands to daily rows, merges the
raw_symbol and instrument_id mappings by (role, date), then compresses back to
intervals. Roles listed in config `sr3_roles` are not taken from SR3.c.N but built
from the quarterly contract calendar (see resolve_sr3; PLAN Open issue #16), plus one
auxiliary row-set `SR3_aux<n>` (the (n+1)-th contract, used only to look up a pinned
contract's instrument_id on control days). Output data/meta/symbol_map.parquet: role, cont_symbol, d0, d1 (exclusive),
raw_symbol, instrument_id.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from .common import base_parser, client, load_config, meta, roles, write_parquet


def _expand(res: dict, cont: str, col: str) -> pd.DataFrame:
    rows = []
    for iv in res.get("result", {}).get(cont, []):
        for d in pd.date_range(iv["d0"], pd.Timestamp(iv["d1"]) - pd.Timedelta(days=1), freq="D"):
            rows.append({"date": d.date(), col: iv["s"]})
    return pd.DataFrame(rows, columns=["date", col])


def _resolve(cl, **kw) -> dict:
    res = cl.symbology.resolve(**kw)
    if res.get("not_found") or res.get("partial"):
        print(f"  ! {kw['symbols'][:3]} {kw['start_date']}..{kw['end_date']} {kw['stype_in']}->{kw['stype_out']}: "
              f"not_found={res.get('not_found')} partial={res.get('partial')}")
    return res


def resolve_role(cl, dataset: str, cont: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """GLBX.MDP3 does not support continuous->raw_symbol (422), so resolve in two
    steps: continuous->instrument_id, then instrument_id->raw_symbol over the same
    dates (CME instrument ids can be reused, so the join is by (date, id))."""
    parts = []
    y0 = start
    while y0 < end:
        y1 = min(dt.date(y0.year + 1, 1, 1), end)
        r1 = _resolve(cl, dataset=dataset, symbols=[cont], stype_in="continuous", stype_out="instrument_id",
                      start_date=y0, end_date=y1)
        ids = _expand(r1, cont, "instrument_id")
        if not ids.empty:
            uniq = sorted(ids["instrument_id"].unique())
            r2 = _resolve(cl, dataset=dataset, symbols=uniq, stype_in="instrument_id", stype_out="raw_symbol",
                          start_date=y0, end_date=y1)
            raw = pd.concat([_expand(r2, i, "raw_symbol").assign(instrument_id=i) for i in uniq])
            parts.append(ids.merge(raw, on=["date", "instrument_id"], how="left"))
        y0 = y1
    out = pd.concat(parts).drop_duplicates("date", keep="last").sort_values("date")
    miss = out["raw_symbol"].isna().sum()
    if miss:
        print(f"  ! {cont}: {miss} days with instrument_id but no raw_symbol")
    return out


MONTH_CODE = {3: "H", 6: "M", 9: "U", 12: "Z"}


def third_wed(y: int, m: int) -> dt.date:
    d = dt.date(y, m, 15)
    return d + dt.timedelta(days=(2 - d.weekday()) % 7)


def sr3_quarterly_targets(start: dt.date, end: dt.date, n: int) -> pd.DataFrame:
    """Daily (date, idx, raw_symbol) for the first n quarterly SR3 contracts whose
    reference quarter starts on or after that date (specs §4.1b, Open issue #16).

    SR3 contract month M (Mar/Jun/Sep/Dec): reference quarter = [3rd Wed of M-3,
    3rd Wed of M). "Starts on or after d" keeps the IMM-Wednesday contract on an
    FOMC that falls on the 3rd Wednesday: no SOFR fixing of that quarter is known
    before the 14:00 statement. GLBX raw symbols use a one-digit year (SR3U4)."""
    cons = []
    for y in range(start.year - 1, end.year + 4):
        for m, code in MONTH_CODE.items():
            pm, py = (m - 3, y) if m > 3 else (12, y - 1)
            cons.append((third_wed(py, pm), f"SR3{code}{y % 10}"))
    cons.sort()
    rows = []
    for d in pd.date_range(start, end - dt.timedelta(days=1), freq="D").date:
        live = [c for c in cons if c[0] >= d][:n]
        rows += [{"date": d, "idx": i, "raw_symbol": c[1]} for i, c in enumerate(live)]
    return pd.DataFrame(rows)


def resolve_sr3(cl, dataset: str, start: dt.date, end: dt.date, n: int) -> dict[int, pd.DataFrame]:
    """{idx: daily (date, raw_symbol, instrument_id)}; dates before a contract is listed drop out."""
    tg = sr3_quarterly_targets(start, end, n)
    tg["year"] = [d.year for d in tg["date"]]
    ids = []
    for y, g in tg.groupby("year"):
        syms = sorted(g["raw_symbol"].unique())
        y0, y1 = g["date"].min(), g["date"].max() + dt.timedelta(days=1)
        r = _resolve(cl, dataset=dataset, symbols=syms, stype_in="raw_symbol", stype_out="instrument_id",
                     start_date=y0, end_date=y1)
        ids += [_expand(r, s_, "instrument_id").assign(raw_symbol=s_) for s_ in syms]
    ids = pd.concat(ids).drop_duplicates(["date", "raw_symbol"], keep="last")
    out = tg.merge(ids, on=["date", "raw_symbol"], how="inner")
    out["instrument_id"] = out["instrument_id"].astype("int64")
    return {i: g[["date", "raw_symbol", "instrument_id"]] for i, g in out.groupby("idx")}


def compress(daily: pd.DataFrame) -> pd.DataFrame:
    daily = daily.sort_values("date").reset_index(drop=True)
    key = daily["raw_symbol"].astype(str) + "|" + daily["instrument_id"].astype(str)
    gap = pd.to_datetime(daily["date"]).diff().dt.days.ne(1)
    grp = (key.ne(key.shift()) | gap).cumsum()
    out = daily.groupby(grp).agg(d0=("date", "first"), d1=("date", "last"),
                                 raw_symbol=("raw_symbol", "first"), instrument_id=("instrument_id", "first"))
    out["d1"] = out["d1"].map(lambda d: d + dt.timedelta(days=1))
    return out.reset_index(drop=True)


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--roles", nargs="+", default=None,
                    help="rebuild only these roles (SR3 roles also rebuild the aux row-set); other roles' rows are kept")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = meta(cfg, "symbol_map.parquet")
    if out.exists() and not args.force and not args.roles:
        print(f"{out} exists; --force to rebuild")
        return
    cl = client()
    start = cfg["sample"]["start"] - dt.timedelta(days=60)
    end = cfg["sample"]["end"] + dt.timedelta(days=1)
    frames = []
    sr3 = cfg.get("sr3_roles") or {}
    todo = set(args.roles or roles(cfg))
    if sr3 and not todo & set(sr3["roles"]):
        sr3 = {}
    # one extra contract (aux) so a pinned SR3_3 is still findable on control days before an IMM date
    sr3_daily = resolve_sr3(cl, cfg["dataset"], start, end, len(sr3["roles"]) + 1) if sr3 else {}
    for role, cont in roles(cfg).items():
        if role not in todo:
            continue
        if role in sr3.get("roles", []):
            i = sr3["roles"].index(role)
            daily, cont = sr3_daily[i], f"SR3.q.{i}"  # q = quarterly, reference quarter not started
        else:
            daily = resolve_role(cl, cfg["dataset"], cont, start, end)
        iv = compress(daily.dropna())
        iv.insert(0, "cont_symbol", cont)
        iv.insert(0, "role", role)
        frames.append(iv)
        print(f"{role:6s} {cont:9s} {len(iv):4d} intervals, {daily['date'].min()} … {daily['date'].max()}, "
              f"e.g. {iv['raw_symbol'].tail(3).tolist()}")
    if sr3:
        i = len(sr3["roles"])
        iv = compress(sr3_daily[i])
        iv.insert(0, "cont_symbol", f"SR3.q.{i}")
        iv.insert(0, "role", f"SR3_aux{i}")
        frames.append(iv)
    if args.roles and out.exists():
        old = pd.read_parquet(out)
        drop = set(r for r in todo) | ({f"SR3_aux{len(sr3['roles'])}"} if sr3 else set())
        frames.insert(0, old[~old.role.isin(drop)])
    sm = pd.concat(frames, ignore_index=True)
    sm["instrument_id"] = sm["instrument_id"].astype("int64")
    write_parquet(sm, out)
    print(f"wrote {out} ({len(sm)} rows)")


def lookup(sm: pd.DataFrame) -> dict:
    """{(role, date): (raw_symbol, instrument_id)} daily lookup."""
    d = {}
    for r in sm.itertuples():
        for day in pd.date_range(r.d0, pd.Timestamp(r.d1) - pd.Timedelta(days=1), freq="D"):
            d[(r.role, day.date())] = (r.raw_symbol, int(r.instrument_id))
    return d


if __name__ == "__main__":
    main()
