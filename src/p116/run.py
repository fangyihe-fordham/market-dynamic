"""Main loop shared by `pilot` and `full` (SKILL.md 主循环).

unit = (date, schema). One request per unit with all raw symbols of that date.
Order per date: definition -> status -> mbp-10 -> trades -> mbo.
"""
from __future__ import annotations

import datetime as dt
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import constants as C
from .common import (NS_PER_S, append_csv, client, dir_bytes, fullday_ns, load_config, meta, ns_to_iso,
                     peak_rss_mb, rpath, symbols_hash, to_date, window_ns, write_parquet)
from .estimate import unit_request
from .features.book import bbo_events, mbp_minute, mbp_second, reduce_mbp
from .features.mbo import MBOAccumulator
from .features.status import nontrading_intervals, velocity_logic, window_status
from .features.trades import trades_minute

SCHEMA_ORDER = ["definition", "status", "mbp-10", "trades", "mbo"]
DL_FIELDS = ["ts_start", "ts_end", "date", "schema", "n_symbols", "symbols_hash", "est_bytes", "file_bytes",
             "n_records", "status", "error_msg", "peak_rss_mb"]
Q_FIELDS = ["date", "schema", "instrument_id", "raw_symbol", "n_records", "n_bad_ts_recv", "n_maybe_bad_book",
            "n_crossed", "n_side_none", "sec_nontrading", "n_vl_events", "sec_vl", "minutes_missing", "warn"]
KEYS = ["date", "day_type", "event_id", "role", "raw_symbol", "instrument_id"]


class ScratchCapError(RuntimeError):
    pass


class Runner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.cl = client()
        self.scratch = rpath(cfg, cfg["storage"]["scratch_dir"])
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.feat = rpath(cfg, "data/features")
        self.dl_log = rpath(cfg, "logs/download_log.csv")
        self.q_log = rpath(cfg, "logs/quality_log.csv")
        self.cap = cfg["storage"]["scratch_cap_gb"] * 1e9
        self.peak_scratch = 0

    # ------------------------------------------------------------ bookkeeping
    def log_df(self) -> pd.DataFrame:
        if not self.dl_log.exists():
            return pd.DataFrame(columns=DL_FIELDS)
        return pd.read_csv(self.dl_log, dtype={"date": str})

    def part(self, table: str, d, schema: str, tag: str = "") -> Path:
        return self.feat / table / f"year={d.year}" / f"part-{d}_{schema}{tag}.parquet"

    def read_part(self, table, d, schema, tag="") -> pd.DataFrame | None:
        p = self.part(table, d, schema, tag)
        return pd.read_parquet(p) if p.exists() else None

    # ------------------------------------------------------------ main loop
    def run(self, jobs: pd.DataFrame, retry_skipped: bool = False, reverse: bool = False) -> dict:
        """retry_skipped: give units already marked error/skip two fresh attempts (PLAN 4.6).
        reverse: newest date first (user 2026-11-12: run 2026 backward)."""
        stats = {"done": 0, "empty": 0, "error": 0, "skip": 0, "already": 0}
        t_start = time.time()
        for d in sorted(jobs["date"].unique(), reverse=reverse):
            for schema in SCHEMA_ORDER:
                ju = jobs[(jobs.date == d) & (jobs.schema == schema)]
                if ju.empty:
                    continue
                log = self.log_df()
                lu = log[(log.date == str(d)) & (log.schema == schema)]
                if (lu.status.isin(["done", "empty"])).any():
                    stats["already"] += 1
                    continue
                if (lu.status == "skip").any() and not retry_skipped:
                    stats["skip"] += 1
                    continue
                prior_err = 0 if retry_skipped else int((lu.status == "error").sum())
                for attempt in range(prior_err, 2):
                    st = self.unit(d, schema, ju)
                    if st != "error":
                        break
                else:
                    st = "skip"
                    append_csv(self.dl_log, {"ts_start": ns_to_iso(time.time_ns()), "date": str(d), "schema": schema,
                                             "status": "skip", "error_msg": "failed twice"}, DL_FIELDS)
                stats[st] += 1
                print(f"[{d} {schema:10s}] {st}   scratch={dir_bytes(self.scratch) / 1e9:.2f}GB "
                      f"rss_peak={peak_rss_mb()}MB  elapsed={time.time() - t_start:.0f}s", flush=True)
        stats["elapsed_s"] = round(time.time() - t_start)
        stats["peak_scratch_gb"] = round(self.peak_scratch / 1e9, 3)
        return stats

    def split_symbols(self, req: dict, limit: float) -> list[tuple[list[str], int]]:
        """First-fit-decreasing groups of symbols with billable size <= limit each
        (PLAN Open issue #20: specs §7 says split a unit whose estimate > scratch_cap/2).
        A single symbol above the limit gets its own group."""
        sizes = {s: self.cl.metadata.get_billable_size(**{**req, "symbols": [s]}) for s in req["symbols"]}
        bins: list[list] = []
        for s in sorted(sizes, key=sizes.get, reverse=True):
            for b in bins:
                if b[1] + sizes[s] <= limit:
                    b[0].append(s)
                    b[1] += sizes[s]
                    break
            else:
                bins.append([[s], sizes[s]])
        return [(sorted(b[0]), b[1]) for b in bins]

    def unit(self, d: dt.date, schema: str, ju: pd.DataFrame) -> str:
        row = {"ts_start": ns_to_iso(time.time_ns()), "date": str(d), "schema": schema}
        paths: list[Path] = []
        try:
            req = unit_request(self.cfg, ju, d, schema)
            row.update(n_symbols=len(req["symbols"]), symbols_hash=symbols_hash(req["symbols"]))
            est = self.cl.metadata.get_billable_size(**req)
            row["est_bytes"] = est
            groups = [(req["symbols"], est)]
            if est > self.cap / 2 and len(req["symbols"]) > 1:
                groups = self.split_symbols(req, self.cap / 2)
                print(f"  {d} {schema}: est {est / 1e9:.2f}GB > cap/2, split into {len(groups)} requests: "
                      + " | ".join(f"{len(g)} syms {b / 1e9:.2f}GB" for g, b in groups), flush=True)
            n, fbytes, warns = 0, 0, []
            if len(groups) > 1:
                warns.append(f"split into {len(groups)} requests")
            for gi, (syms, gest) in enumerate(groups):
                tag = f"-g{gi}" if len(groups) > 1 else ""
                path = self.scratch / f"{d}_{schema}{tag}.dbn.zst"
                paths.append(path)
                used = dir_bytes(self.scratch)
                if used + gest > self.cap:
                    raise ScratchCapError(f"scratch {used / 1e9:.2f}GB + est {gest / 1e9:.2f}GB > cap {self.cap / 1e9}GB")
                if path.exists():
                    path.unlink()
                store = self.cl.timeseries.get_range(**{**req, "symbols": syms}, path=path)
                fbytes += path.stat().st_size
                self.peak_scratch = max(self.peak_scratch, dir_bytes(self.scratch))
                gn, qrows, gw = self.process(store, d, schema, ju[ju.raw_symbol.isin(syms)], tag)
                n += gn
                warns += gw
                for q in qrows:
                    append_csv(self.q_log, {"date": str(d), "schema": schema, **q}, Q_FIELDS)
                del store
                self.dispose_raw(path, d)
            row["file_bytes"] = fbytes
            row["n_records"] = n
            status = "done" if n > 0 else "empty"
            row["error_msg"] = "; ".join(warns)[:500]
        except ScratchCapError:
            raise
        except Exception as e:
            status = "error"
            tb = traceback.format_exc().strip().splitlines()
            row["error_msg"] = (f"{type(e).__name__}: {e} | " + " / ".join(tb[-3:]))[:800]
            print(row["error_msg"])
            for path in paths:
                if path.exists():
                    path.unlink()
        row.update(status=status, ts_end=ns_to_iso(time.time_ns()), peak_rss_mb=peak_rss_mb())
        append_csv(self.dl_log, row, DL_FIELDS)
        return status

    def dispose_raw(self, path: Path, d) -> None:
        if d in self.cfg["storage"]["keep_raw_dates"]:
            arch = self.cfg["storage"].get("archive_dir")
            if arch:
                dst = Path(arch) / path.name
                shutil.copyfile(path, dst)  # sequential whole-file write only
                path.unlink()
            else:
                keep = self.scratch / "keep"
                keep.mkdir(exist_ok=True)
                path.replace(keep / path.name)
        else:
            path.unlink()

    # ------------------------------------------------------------ per schema
    def chunks(self, store, schema):
        n = self.cfg["features"]["mbo_chunk_rows"]
        it = store.to_df(price_type="float", pretty_ts=False, map_symbols=True, count=n)
        for df in it:
            yield df.reset_index()

    def keymap(self, ju: pd.DataFrame) -> pd.DataFrame:
        return ju[KEYS].drop_duplicates()

    def attach(self, feat: pd.DataFrame, km: pd.DataFrame, iid: int, raw: str) -> pd.DataFrame:
        k = km[km.raw_symbol == raw].drop(columns="instrument_id").assign(instrument_id=iid)
        return k.merge(feat.assign(instrument_id=iid), on="instrument_id")

    def process(self, store, d, schema, ju, tag=""):
        t0, ws, we = window_ns(self.cfg, d)
        km = self.keymap(ju)
        want = set(ju.raw_symbol)
        if schema == "definition":
            return self.p_definition(store, d, t0, km, want)
        if schema == "status":
            return self.p_status(store, d, ws, we, km, want)
        if schema == "mbp-10":
            return self.p_mbp(store, d, t0, ws, we, km, want, tag)
        if schema == "trades":
            return self.p_trades(store, d, t0, ws, we, km, want, tag)
        if schema == "mbo":
            return self.p_mbo(store, d, t0, ws, we, km, want, tag)
        raise ValueError(schema)

    def _split(self, store, schema, cols=None, reducer=None):
        """Read in chunks, keep wanted columns, split by symbol."""
        parts: dict[str, list] = {}
        n = 0
        for df in self.chunks(store, schema):
            n += len(df)
            for sym, g in df.groupby("symbol"):
                g = reducer(g) if reducer else (g[cols] if cols else g)
                if "instrument_id" not in g:
                    g = g.assign(instrument_id=df.loc[g.index, "instrument_id"].to_numpy()) if len(g) else g
                parts.setdefault(sym, []).append(g)
        return n, {s: pd.concat(v, ignore_index=True) for s, v in parts.items()}

    def _iid(self, km, raw, frame=None):
        if frame is not None and "instrument_id" in frame and len(frame):
            return int(frame["instrument_id"].iloc[0])
        return int(km.loc[km.raw_symbol == raw, "instrument_id"].iloc[0])

    def _write(self, table, d, schema, frames, tag=""):
        frames = [f for f in frames if f is not None and len(f)]
        if frames:
            write_parquet(pd.concat(frames, ignore_index=True), self.part(table, d, schema, tag))

    def p_definition(self, store, d, t0, km, want):
        n, parts = self._split(store, "definition")
        rows, q = [], []
        for raw in sorted(want):
            g = parts.get(raw)
            if g is None or g.empty:
                q.append({"raw_symbol": raw, "n_records": 0, "warn": "no definition"})
                continue
            g = g.sort_values("ts_recv")
            pre = g[g.ts_recv.astype(np.int64) <= t0]
            r = (pre if len(pre) else g).iloc[-1]
            iid = int(r["instrument_id"])
            feat = pd.DataFrame([{c: r.get(c) for c in ["min_price_increment", "display_factor",
                                                         "unit_of_measure_qty", "expiration", "activation"]}])
            rows.append(self.attach(feat, km, iid, raw))
            q.append({"raw_symbol": raw, "instrument_id": iid, "n_records": len(g)})
        self._write("definitions", d, "definition", rows)
        return n, q, [f"no definition: {x['raw_symbol']}" for x in q if x.get("warn")]

    def p_status(self, store, d, ws, we, km, want):
        n, parts = self._split(store, "status")
        ev, iv, q = [], [], []
        for raw in sorted(want):
            g = parts.get(raw, pd.DataFrame())
            iid = self._iid(km, raw, g)
            if g.empty:
                q.append({"raw_symbol": raw, "instrument_id": iid, "n_records": 0, "warn": "no status"})
                continue
            g = g.astype({"ts_recv": np.int64, "ts_event": np.int64})
            w = window_status(g, ws, we)[["ts_recv", "ts_event", "action", "reason", "trading_event", "is_trading"]]
            ev.append(self.attach(w, km, iid, raw))
            nt = nontrading_intervals(g, ws, we)
            iv.append(self.attach(nt, km, iid, raw))
            vl = velocity_logic(g, ws, we)
            q.append({"raw_symbol": raw, "instrument_id": iid, "n_records": len(g),
                      "sec_nontrading": float(((nt.end_ns - nt.start_ns) / 1e9).sum()) if len(nt) else 0.0, **vl,
                      "warn": "" if (g.ts_recv < ws).any() else "no status before window"})
        self._write("status_events", d, "status", ev)
        self._write("nontrading_intervals", d, "status", iv)
        return n, q, [f"{x['raw_symbol']}: {x['warn']}" for x in q if x.get("warn")]

    def _nt_for(self, d, iid):
        nt = self.read_part("nontrading_intervals", d, "status")
        if nt is None or nt.empty:
            return []
        nt = nt[nt.instrument_id == iid].drop_duplicates(["start_ns", "end_ns"])
        return list(zip(nt.start_ns.astype(np.int64), nt.end_ns.astype(np.int64)))

    def _tick(self, d, iid):
        df = self.read_part("definitions", d, "definition")
        if df is None:
            return np.nan
        x = df.loc[df.instrument_id == iid, "min_price_increment"]
        return float(x.iloc[0]) if len(x) else np.nan

    def p_mbp(self, store, d, t0, ws, we, km, want, tag=""):
        n, parts = self._split(store, "mbp-10",
                               reducer=lambda g: reduce_mbp(g).assign(instrument_id=g["instrument_id"].to_numpy()))
        s0, s1 = (t0 + x * NS_PER_S for x in self.cfg["second_window_s"])
        mins, secs, q, warns = [], [], [], []
        bbo_dir = self.scratch / "bbo"
        bbo_dir.mkdir(exist_ok=True)
        for raw in sorted(want):
            g = parts.get(raw)
            if g is None:
                g = reduce_mbp(pd.DataFrame(columns=["ts_recv", "ts_event", "flags", "bid_px_00", "ask_px_00"]
                                            + C.BID_SZ + C.ASK_SZ))
            iid = self._iid(km, raw, g)
            tick, nt = self._tick(d, iid), self._nt_for(d, iid)
            if not np.isfinite(tick):
                warns.append(f"{raw}: no tick")
            m = mbp_minute(g, t0, ws, we, tick, nt)
            s = mbp_second(g, t0, s0, s1, tick, nt)
            mins.append(self.attach(m, km, iid, raw))
            secs.append(self.attach(s, km, iid, raw))
            write_parquet(bbo_events(g), bbo_dir / f"{d}_{iid}.parquet")
            q.append({"raw_symbol": raw, "instrument_id": iid, "n_records": len(g),
                      "n_bad_ts_recv": int(m.n_bad_ts_recv.sum()), "n_maybe_bad_book": int(m.n_maybe_bad_book.sum()),
                      "n_crossed": int(m.n_crossed.sum()), "sec_nontrading": float(m.sec_nontrading.sum()),
                      "minutes_missing": int((m.n_updates == 0).sum())})
            if len(g) == 0:
                warns.append(f"{raw}: 0 records")
        self._write("mbp_minute", d, "mbp-10", mins, tag)
        self._write("mbp_second", d, "mbp-10", secs, tag)
        self.validate("mbp_minute", d, "mbp-10", len(want), tag)
        return n, q, warns

    def p_trades(self, store, d, t0, ws, we, km, want, tag=""):
        cols = ["ts_recv", "ts_event", "price", "size", "side", "instrument_id"]
        n, parts = self._split(store, "trades", cols=cols)
        out, q, warns = [], [], []
        for raw in sorted(want):
            g = parts.get(raw, pd.DataFrame(columns=cols))
            iid = self._iid(km, raw, g)
            m = trades_minute(g, t0, ws, we, self._nt_for(d, iid))
            out.append(self.attach(m, km, iid, raw))
            q.append({"raw_symbol": raw, "instrument_id": iid, "n_records": len(g),
                      "n_side_none": int((g["side"].astype(str) == C.SIDE_NONE).sum()) if len(g) else 0,
                      "minutes_missing": int((m.n_trades == 0).sum())})
        self._write("trades_minute", d, "trades", out, tag)
        self.validate("trades_minute", d, "trades", len(want), tag)
        return n, q, warns

    def p_mbo(self, store, d, t0, ws, we, km, want, tag=""):
        th = self.cfg["features"]["fleeting_thresholds_s"]
        accs: dict[str, MBOAccumulator] = {}
        bbos: dict[int, pd.DataFrame] = {}
        counts: dict[str, int] = {}
        iids: dict[str, int] = {}
        n = 0
        cols = ["ts_recv", "ts_event", "action", "side", "price", "size", "order_id", "instrument_id"]
        for df in self.chunks(store, "mbo"):
            n += len(df)
            for raw, g in df.groupby("symbol"):
                if raw not in want:
                    continue
                iid = int(g["instrument_id"].iloc[0])
                iids[raw] = iid
                if iid not in bbos:
                    p = self.scratch / "bbo" / f"{d}_{iid}.parquet"
                    bbos[iid] = pd.read_parquet(p) if p.exists() else pd.DataFrame(
                        {"ts_recv": pd.Series(dtype=np.int64), "bid_px_00": [], "ask_px_00": []})
                acc = accs.setdefault(raw, MBOAccumulator(t0, ws, we, th))
                acc.update(g[cols], bbos[iid])
                counts[raw] = counts.get(raw, 0) + len(g)
            del df
        out, q, warns = [], [], []
        for raw in sorted(want):
            iid = iids.get(raw) or self._iid(km, raw)
            acc = accs.get(raw) or MBOAccumulator(t0, ws, we, th)
            m = acc.result()
            out.append(self.attach(m, km, iid, raw))
            if iid not in bbos:
                warns.append(f"{raw}: no BBO for at_best")
            q.append({"raw_symbol": raw, "instrument_id": iid, "n_records": counts.get(raw, 0),
                      "minutes_missing": int((m.n_add == 0).sum())})
        self._write("mbo_minute", d, "mbo", out, tag)
        self.validate("mbo_minute", d, "mbo", len(want), tag)
        # only this request's instruments: a split MBO unit still needs the other groups' BBO
        for raw in want:
            p = self.scratch / "bbo" / f"{d}_{iids.get(raw) or self._iid(km, raw)}.parquet"
            if p.exists():
                p.unlink()
        return n, q, warns

    def validate(self, table, d, schema, n_inst, tag=""):
        df = self.read_part(table, d, schema, tag)
        if df is None or df.empty:
            raise ValueError(f"{table} {d}: no rows written")
        cov = df.groupby("instrument_id")["min_rel"].agg(["min", "max", "nunique"])
        a, b = self.cfg["window_min"]
        bad = cov[(cov["min"] != a) | (cov["max"] != b - 1) | (cov["nunique"] != b - a)]
        if len(bad):
            raise ValueError(f"{table} {d}: minute coverage broken for {bad.index.tolist()}")


# ---------------------------------------------------------------- entry helpers
def append_run_log(cfg, stage, stats, extra=""):
    plan = rpath(cfg, "PLAN.md")
    line = (f"| {dt.date.today()} | {stage} | {stats.get('elapsed_s', '')}s | "
            f"{stats.get('downloaded_gb', '')} | {stats.get('rows', '')} | {stats.get('error', 0)} | {extra} |\n")
    with open(plan, "a") as f:
        f.write(line)
