"""Stage `calendar` (specs §4.3): qualifying trading days per role.

    python -m p116.calendar --config config.yaml

A date is OK for a role iff the continuous symbol has an ohlcv-1h bar starting at
each of 12:00, 13:00, 14:00, 15:00 ET. daily_volume = sum of ohlcv-1h volumes per UTC day (== ohlcv-1d volume).
Output data/meta/trading_days.parquet: role, date, ok_1216, n_hours_1216 (0-4, diagnostic),
daily_volume, front_raw_symbol.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from .common import base_parser, client, load_config, meta, roles, rpath, write_parquet
from .symbols import lookup

HOURS = {12, 13, 14, 15}


def fetch_chunked(cl, cfg, cont, schema, start, end, cache_dir, months):
    """Fetch [start, end) in `months`-long chunks, caching each chunk as parquet so a
    rerun never re-downloads (and re-bills) what already arrived. 3 tries per chunk."""
    import time

    cache_dir.mkdir(parents=True, exist_ok=True)
    out = []
    a = pd.Timestamp(start)
    while a < pd.Timestamp(end):
        b = min(a + pd.DateOffset(months=months), pd.Timestamp(end))
        f = cache_dir / f"{schema}_{a:%Y%m%d}_{b:%Y%m%d}.parquet"
        if not f.exists():
            for i in range(3):
                try:
                    t = time.time()
                    df = cl.timeseries.get_range(dataset=cfg["dataset"], symbols=[cont], stype_in="continuous",
                                                 schema=schema, start=a.date(), end=b.date()).to_df()
                    break
                except Exception as e:
                    print(f"    {cont} {schema} {a.date()}..{b.date()} try {i + 1}: {type(e).__name__}", flush=True)
                    if i == 2:
                        raise
                    time.sleep(10 * (i + 1))
            df = df.reset_index()[["ts_event", "open", "high", "low", "close", "volume", "instrument_id"]]
            df.to_parquet(f, index=False)
            print(f"    {cont} {schema} {a.date()}..{b.date()}: {len(df)} bars, {time.time() - t:.0f}s", flush=True)
        out.append(pd.read_parquet(f))
        a = b
    return pd.concat(out, ignore_index=True)


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    out = meta(cfg, "trading_days.parquet")
    if out.exists() and not args.force:
        print(f"{out} exists; --force to rebuild")
        return
    cl = client()
    cl.timeseries.TIMEOUT = 240  # long OHLCV requests on continuous symbols can exceed the 100s default
    sm = pd.read_parquet(meta(cfg, "symbol_map.parquet"))
    lk = lookup(sm)
    start = cfg["sample"]["start"] - dt.timedelta(days=60)
    end = cfg["sample"]["end"] + dt.timedelta(days=1)
    conts = list(roles(cfg).values())
    for schema in ("ohlcv-1h",):
        cost = cl.metadata.get_cost(dataset=cfg["dataset"], symbols=conts, stype_in="continuous",
                                    schema=schema, start=start, end=end)
        print(f"{schema}: est cost ${cost:.2f}", flush=True)
    cache = rpath(cfg, cfg["storage"]["scratch_dir"]) / "calendar_cache"
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for role, cont in roles(cfg).items():
        h = fetch_chunked(cl, cfg, cont, "ohlcv-1h", start, end, cache / role, months=3).copy()
        h["ts_event"] = pd.to_datetime(h["ts_event"], utc=True).dt.tz_convert(cfg["tz"])
        h["date"] = h["ts_event"].dt.date
        h["hour"] = h["ts_event"].dt.hour
        nh = h[h["hour"].isin(HOURS)].groupby("date")["hour"].nunique()
        ok = nh.eq(len(HOURS))
        # daily_volume = sum of hourly volumes per UTC day (identical to an ohlcv-1d bar's volume;
        # avoids separate ohlcv-1d requests, which were the slowest on the API)
        vol = h.groupby(h["ts_event"].dt.tz_convert("UTC").dt.date)["volume"].sum()
        days = pd.bdate_range(start, end - dt.timedelta(days=1)).date
        td = pd.DataFrame({"role": role, "date": days})
        td["ok_1216"] = td["date"].map(ok).fillna(False).astype(bool)
        td["n_hours_1216"] = td["date"].map(nh).fillna(0).astype(int)
        td["daily_volume"] = td["date"].map(vol).astype("float")
        td["front_raw_symbol"] = [lk.get((role, x), (None, None))[0] for x in td["date"]]
        frames.append(td)
        print(f"{role:6s} ok_1216 days: {td.ok_1216.sum()}/{len(td)}  (first ok {td.loc[td.ok_1216, 'date'].min()})")
    td = pd.concat(frames, ignore_index=True)
    write_parquet(td, out)
    print(f"wrote {out} ({len(td)} rows)")


if __name__ == "__main__":
    main()
