"""Shared helpers: config loading, paths, time conversion, logging utilities."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import os
import resource
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

NS_PER_S = 1_000_000_000
NS_PER_MIN = 60 * NS_PER_S


# ---------------------------------------------------------------- config / paths
def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = path.parent
    for k in ("start", "end"):
        cfg["sample"][k] = to_date(cfg["sample"][k])
    cfg["pilot"]["event_dates"] = [to_date(d) for d in cfg["pilot"]["event_dates"]]
    cfg["storage"]["keep_raw_dates"] = [to_date(d) for d in cfg["storage"]["keep_raw_dates"] or []]
    return cfg


def rpath(cfg: dict, rel: str | Path) -> Path:
    """Path relative to the repo root (directory containing config.yaml)."""
    return cfg["_root"] / rel


def meta(cfg: dict, name: str) -> Path:
    return rpath(cfg, "data/meta") / name


def base_parser(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--force", action="store_true", help="rebuild output even if it exists")
    return ap


def roles(cfg: dict) -> dict[str, str]:
    return dict(cfg["roles"])


def mbo_roles(cfg: dict) -> list[str]:
    m = cfg.get("mbo_roles", "all")
    return list(cfg["roles"]) if m == "all" else list(m)


def client():
    """Databento Historical client. Key only from env; never printed."""
    import databento as db

    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        sys.exit("DATABENTO_API_KEY is not set in the environment.")
    return db.Historical(key)


# ---------------------------------------------------------------- time
def to_date(x) -> dt.date:
    if isinstance(x, dt.datetime):
        return x.date()
    if isinstance(x, dt.date):
        return x
    return pd.Timestamp(x).date()


def et_to_utc_ns(d, clock: str, tz: str = "America/New_York") -> int:
    """Local wall-clock time `clock` on date `d` in `tz` -> UTC nanoseconds."""
    d = to_date(d)
    h, m, s = (int(x) for x in clock.split(":"))
    local = dt.datetime(d.year, d.month, d.day, h, m, s, tzinfo=ZoneInfo(tz))
    return int(local.timestamp()) * NS_PER_S


def t0_ns(cfg: dict, d) -> int:
    return et_to_utc_ns(d, cfg["event_clock"], cfg["tz"])


def window_ns(cfg: dict, d) -> tuple[int, int, int]:
    """(t0, start, end) for the download window; end exclusive."""
    t0 = t0_ns(cfg, d)
    a, b = cfg["window_min"]
    return t0, t0 + a * NS_PER_MIN, t0 + b * NS_PER_MIN


def fullday_ns(d) -> tuple[int, int]:
    """Range for status/definition: [D-1 00:00 UTC, D+1 00:00 UTC).

    Starts one UTC day early so the status that opened the CME session
    (previous evening ET) is included and the window-start state is known.
    """
    d = to_date(d)
    start = pd.Timestamp(d - dt.timedelta(days=1), tz="UTC").value
    end = pd.Timestamp(d + dt.timedelta(days=1), tz="UTC").value
    return int(start), int(end)


def bucket(ts, t0: int, size_ns: int) -> np.ndarray:
    """floor((ts - t0) / size). Exact integer math; works for negatives."""
    return np.floor_divide(np.asarray(ts, dtype=np.int64) - np.int64(t0), np.int64(size_ns))


def ns_to_iso(ns: int) -> str:
    return pd.Timestamp(ns, tz="UTC").isoformat()


# ---------------------------------------------------------------- logging
def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 1e6 if sys.platform == "darwin" else r / 1e3, 1)


def symbols_hash(symbols) -> str:
    return hashlib.sha1(",".join(sorted(symbols)).encode()).hexdigest()[:12]


def append_csv(path: Path, row: dict, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def dir_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
