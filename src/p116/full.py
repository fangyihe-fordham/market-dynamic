"""Stage `full`: main loop over all jobs, filterable by --years / --roles.

    python -m p116.full --config config.yaml --years 2017-2018 [--roles ES,NQ] [--reverse]

Refuses to run unless PLAN.md Gate 3 has been ticked by a human.
"""
from __future__ import annotations

import json

import pandas as pd

from .common import base_parser, load_config, meta, rpath
from .run import Runner, append_run_log


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--years", default=None, help="e.g. 2017-2018 or 2021")
    ap.add_argument("--roles", default=None, help="comma separated roles")
    ap.add_argument("--retry-skipped", action="store_true", help="retry units marked error/skip (PLAN 4.6)")
    ap.add_argument("--reverse", action="store_true", help="newest date first")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if "- [x] Gate 3 通过" not in rpath(cfg, "PLAN.md").read_text():
        raise SystemExit("Gate 3 未通过（PLAN.md 需由人勾选）——不能跑 full。")
    jobs = pd.read_parquet(meta(cfg, "jobs.parquet"))
    if args.years:
        a, _, b = args.years.partition("-")
        y = jobs.date.map(lambda d: d.year)
        jobs = jobs[(y >= int(a)) & (y <= int(b or a))]
    if args.roles:
        jobs = jobs[jobs.role.isin(args.roles.split(","))]
    print(f"full: {jobs.date.nunique()} dates, {len(jobs[['date', 'schema']].drop_duplicates())} units")
    stats = Runner(cfg).run(jobs, retry_skipped=args.retry_skipped, reverse=args.reverse)
    print(stats)
    with open(rpath(cfg, "logs/run_stats.jsonl"), "a") as f:
        f.write(json.dumps({"stage": f"full {args.years or ''} {args.roles or ''}", **stats}, default=str) + "\n")
    append_run_log(cfg, f"full {args.years or ''} {args.roles or ''}".strip(), stats)


if __name__ == "__main__":
    main()
