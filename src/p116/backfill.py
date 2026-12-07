"""Stage `backfill` (specs §10.5): v1.1 tables for dates that were already done before v1.1 was
deployed into the main loop. Downloads only the narrow windows, computes in `bf` mode, and writes
data/features/<table>/year=YYYY/part-<date>_bf.parquet.

    python -m p116.backfill --config config.yaml [--years 2024-2026] [--tables mbo_second,book_ext_minute,trade_cost_minute]
                            [--dry-run] [--retry-skipped]

- Pending dates: mbp-10, trades and mbo all done in logs/download_log.csv, but a part file of a
  requested new table is missing for that date.
- Dates in storage.keep_raw_dates whose raw files are in data/scratch/keep/ are read locally.
- Downloads are serial; refuses to start while a `p116.full` process is running.
- Per date: estimate -> scratch cap check -> download -> compute -> write -> validate -> log -> delete raw.
  Any error is logged and the next date continues; a date with 2 errors is marked skip.
- Log: logs/backfill_log.csv (download_log fields + win_start_utc_ns, win_end_utc_ns, tables).
"""
from __future__ import annotations

import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (append_csv, base_parser, client, dir_bytes, load_config, meta, ns_to_iso, peak_rss_mb,
                     rpath, symbols_hash, to_date, write_parquet)
from .run import DL_FIELDS
from .v11 import TABLES, bf_windows, compute_day, keep_files

BF_FIELDS = DL_FIELDS + ["win_start_utc_ns", "win_end_utc_ns", "tables"]
NEEDS = {"book_ext_minute": {"mbp-10"}, "trade_cost_minute": {"mbp-10", "trades"}, "mbo_second": {"mbp-10", "mbo"}}
COVER = {"book_ext_minute": ("min_rel", -30, 29), "trade_cost_minute": ("min_rel", -30, 29),
         "mbo_second": ("sec_rel", -60, 59)}


def pending_dates(log: pd.DataFrame, feat_dir: Path, tables=TABLES) -> list[str]:
    last = log.groupby(["date", "schema"])["status"].last().unstack()
    need = [s for s in ("mbp-10", "trades", "mbo") if s in last.columns]
    if len(need) < 3:
        return []
    ok = last[need].isin(["done", "empty"]).all(axis=1)
    out = []
    for d in sorted(last.index[ok]):
        y = str(d)[:4]
        if any(not list((Path(feat_dir) / t / f"year={y}").glob(f"part-{d}_*.parquet")) for t in tables):
            out.append(str(d))
    return out


class ScratchCapError(RuntimeError):
    pass


def full_running() -> bool:
    r = subprocess.run(["pgrep", "-f", r"python.*-m p116\.full"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def validate(frames: dict, tables, per_trade: pd.DataFrame) -> None:
    for t in tables:
        df = frames[t]
        if df.empty:
            raise ValueError(f"{t}: no rows")
        k, a, b = COVER[t]
        cov = df.groupby("instrument_id")[k].agg(["min", "max", "nunique"])
        bad = cov[(cov["min"] > a) | (cov["max"] < b) | (cov["nunique"] < b - a + 1)]
        if len(bad):
            raise ValueError(f"{t}: {k} coverage broken for {bad.index.tolist()}")
        allna = [c for c in df.columns if df[c].isna().all()]
        if allna:
            raise ValueError(f"{t}: all-NaN columns {allna}")
    if "trade_cost_minute" in tables and len(per_trade):
        for h in ("1s", "5s", "60s"):
            ok = per_trade[f"rs_{h}"].notna()
            err = (per_trade.loc[ok, "es"] - per_trade.loc[ok, f"rs_{h}"] - per_trade.loc[ok, f"pi_{h}"]).abs()
            if len(err) and err.max() >= 1e-9:
                raise ValueError(f"trade_cost: es != rs_{h} + pi_{h} (max err {err.max():.2e})")


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--years", default=None)
    ap.add_argument("--tables", default=",".join(TABLES))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retry-skipped", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tables = [t for t in args.tables.split(",") if t]
    assert set(tables) <= set(TABLES), tables
    schemas = sorted(set().union(*[NEEDS[t] for t in tables]), key=["mbp-10", "trades", "mbo"].index)
    feat = rpath(cfg, "data/features")
    log = pd.read_csv(rpath(cfg, "logs/download_log.csv"), dtype={"date": str})
    dates = pending_dates(log, feat, tables)
    if args.years:
        a, _, b = args.years.partition("-")
        dates = [d for d in dates if int(a) <= int(d[:4]) <= int(b or a)]
    jobs = pd.read_parquet(meta(cfg, "jobs.parquet"))
    jobs["date_s"] = jobs.date.astype(str)
    print(f"backfill: {len(dates)} dates pending, tables={tables}, schemas={schemas}")
    cl = client()

    if args.dry_run:
        tot = {s: [0, 0.0] for s in schemas}
        for d in dates:
            w = bf_windows(d, cfg["event_clock"], cfg["tz"])
            for s in schemas:
                syms = sorted(jobs[(jobs.date_s == d) & (jobs.schema == s)].raw_symbol.unique())
                req = dict(dataset=cfg["dataset"], start=w[s][0], end=w[s][1], schema=s, stype_in="raw_symbol",
                           symbols=syms)
                tot[s][0] += cl.metadata.get_billable_size(**req)
                tot[s][1] += cl.metadata.get_cost(**req)
        for s, (b, c) in tot.items():
            print(f"  {s:7s} {b / 1e9:8.2f} GB uncompressed  ${c:8.2f}")
        print(f"  total   {sum(v[0] for v in tot.values()) / 1e9:8.2f} GB  ${sum(v[1] for v in tot.values()):8.2f}")
        return
    if full_running():
        raise SystemExit("a `p116.full` process is running; backfill and full must not run at the same time")

    blog = rpath(cfg, "logs/backfill_log.csv")
    scratch = rpath(cfg, cfg["storage"]["scratch_dir"])
    cap = cfg["storage"]["scratch_cap_gb"] * 1e9
    keep_dates = {str(x) for x in cfg["storage"]["keep_raw_dates"]}
    stats = {"done": 0, "error": 0, "skip": 0}
    t_start = time.time()
    for d in dates:
        prior = pd.read_csv(blog, dtype={"date": str}) if blog.exists() else pd.DataFrame(columns=BF_FIELDS)
        prior = prior[prior.date == d]
        if not args.retry_skipped and ((prior.status == "skip").any() or (prior.status == "error").sum() >= 2):
            if not (prior.status == "skip").any():
                append_csv(blog, {"ts_start": ns_to_iso(time.time_ns()), "date": d, "schema": "compute",
                                  "status": "skip", "error_msg": "failed twice"}, BF_FIELDS)
            stats["skip"] += 1
            continue
        w = bf_windows(d, cfg["event_clock"], cfg["tz"])
        files, raw = {"mbp-10": [], "trades": [], "mbo": []}, []
        kf = keep_files(cfg, to_date(d)) if d in keep_dates else None
        status, msg, n_rows = "done", "", 0
        try:
            for s in schemas:
                if kf and kf[s]:
                    files[s] = kf[s]
                    continue
                syms = sorted(jobs[(jobs.date_s == d) & (jobs.schema == s)].raw_symbol.unique())
                req = dict(dataset=cfg["dataset"], start=w[s][0], end=w[s][1], schema=s, stype_in="raw_symbol",
                           symbols=syms)
                row = {"ts_start": ns_to_iso(time.time_ns()), "date": d, "schema": s, "n_symbols": len(syms),
                       "symbols_hash": symbols_hash(syms), "win_start_utc_ns": w[s][0], "win_end_utc_ns": w[s][1],
                       "tables": ",".join(tables)}
                est = cl.metadata.get_billable_size(**req)
                row["est_bytes"] = est
                if dir_bytes(scratch) + est > cap:
                    raise ScratchCapError(f"scratch {dir_bytes(scratch) / 1e9:.2f}GB + est {est / 1e9:.2f}GB > cap")
                if est > cap / 2:
                    raise ValueError(f"{s} estimate {est / 1e9:.2f} GB > scratch_cap/2; split not implemented for backfill")
                path = scratch / f"bf_{d}_{s}.dbn.zst"
                raw.append(path)
                cl.timeseries.get_range(**req, path=path)
                row.update(file_bytes=path.stat().st_size, status="downloaded", ts_end=ns_to_iso(time.time_ns()),
                           peak_rss_mb=peak_rss_mb())
                append_csv(blog, row, BF_FIELDS)
                files[s] = [path]
            res = compute_day(cfg, to_date(d), files, mode="bf")
            validate(res, tables, res["_trades"])
            for t in tables:
                write_parquet(res[t], feat / t / f"year={d[:4]}" / f"part-{d}_bf.parquet")
                n_rows += len(res[t])
        except ScratchCapError:
            raise
        except Exception as e:
            status = "error"
            tb = traceback.format_exc().strip().splitlines()
            msg = (f"{type(e).__name__}: {e} | " + " / ".join(tb[-3:]))[:800]
            print(msg)
        finally:
            for p in raw:
                if p.exists():
                    p.unlink()
        append_csv(blog, {"ts_start": ns_to_iso(time.time_ns()), "ts_end": ns_to_iso(time.time_ns()), "date": d,
                          "schema": "compute", "n_records": n_rows, "status": status, "error_msg": msg,
                          "peak_rss_mb": peak_rss_mb(), "tables": ",".join(tables)}, BF_FIELDS)
        stats[status] += 1
        print(f"[{d}] {status}  rows={n_rows}  elapsed={time.time() - t_start:.0f}s", flush=True)
    stats["elapsed_s"] = round(time.time() - t_start)
    print(stats)


if __name__ == "__main__":
    main()
