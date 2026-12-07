"""Stage `pilot`: config.pilot.event_dates events + their control days, all roles/schemas.

    python -m p116.pilot --config config.yaml
"""
from __future__ import annotations

import pandas as pd

import json

from .common import base_parser, dir_bytes, load_config, meta, rpath
from .run import Runner, append_run_log


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--retry-skipped", action="store_true", help="retry units marked error/skip (PLAN 4.6)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    jobs = pd.read_parquet(meta(cfg, "jobs.parquet"))
    ev_ids = {f"FOMC_{d:%Y%m%d}" for d in cfg["pilot"]["event_dates"]}
    pj = jobs[jobs.event_id.isin(ev_ids)]
    if pj.empty:
        raise SystemExit(f"no jobs for {ev_ids}")
    print(f"pilot: {pj.date.nunique()} dates, {len(pj[['date', 'schema']].drop_duplicates())} units, "
          f"{pj.raw_symbol.nunique()} symbols")
    stats = Runner(cfg).run(pj, retry_skipped=args.retry_skipped)
    stats["downloaded_gb"] = round(pd.read_csv(rpath(cfg, "logs/download_log.csv"))["file_bytes"].fillna(0).sum() / 1e9, 3)
    stats["features_gb"] = round(dir_bytes(rpath(cfg, "data/features")) / 1e9, 3)
    print(stats)
    with open(rpath(cfg, "logs/run_stats.jsonl"), "a") as f:
        f.write(json.dumps({"stage": "pilot", **stats}, default=str) + "\n")
    append_run_log(cfg, "pilot", stats, f"peak scratch {stats['peak_scratch_gb']}GB; features {stats['features_gb']}GB")


if __name__ == "__main__":
    main()
