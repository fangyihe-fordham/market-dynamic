"""Stage `estimate` (specs §7): sample dates stratified by year, get_billable_size per
(date, schema) with exactly the production request, extrapolate to full sample.

    python -m p116.estimate --config config.yaml [--n 10]
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import base_parser, client, fullday_ns, load_config, meta, window_ns


def unit_request(cfg, jobs_unit: pd.DataFrame, d, schema) -> dict:
    start, end = fullday_ns(d) if schema in cfg["schemas_fullday"] else window_ns(cfg, d)[1:]
    return dict(dataset=cfg["dataset"], start=start, end=end, schema=schema, stype_in="raw_symbol",
                symbols=sorted(jobs_unit["raw_symbol"].unique()))


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cl = client()
    jobs = pd.read_parquet(meta(cfg, "jobs.parquet"))
    dates = pd.Series(sorted(jobs["date"].unique()))
    years = dates.map(lambda d: d.year)
    rng = np.random.default_rng(116)
    per = max(1, args.n // years.nunique())
    pick = []
    for y, g in dates.groupby(years):
        pick += list(rng.choice(g.to_numpy(), size=min(per, len(g)), replace=False))
    pick = sorted(pick)[: max(args.n, len(pick))]
    rows = []
    for d in pick:
        for schema, ju in jobs[jobs.date == d].groupby("schema"):
            req = unit_request(cfg, ju, d, schema)
            b = cl.metadata.get_billable_size(**req)
            c = cl.metadata.get_cost(**req)
            rows.append({"date": d, "schema": schema, "n_symbols": len(req["symbols"]), "est_bytes": b, "cost_usd": c})
            print(f"{d} {schema:10s} {len(req['symbols']):2d} syms  {b / 1e9:7.3f} GB  ${c:.2f}")
    est = pd.DataFrame(rows)
    n_dates = jobs.groupby("schema")["date"].nunique()
    summ = est.groupby("schema").agg(mean_gb=("est_bytes", lambda x: x.mean() / 1e9),
                                     p90_gb=("est_bytes", lambda x: x.quantile(0.9) / 1e9),
                                     max_gb=("est_bytes", lambda x: x.max() / 1e9),
                                     mean_cost=("cost_usd", "mean"))
    summ["n_dates"] = n_dates
    summ["total_gb_uncompressed"] = summ["mean_gb"] * summ["n_dates"]
    summ["total_cost_usd"] = summ["mean_cost"] * summ["n_dates"]
    est.to_csv(meta(cfg, "size_estimate.csv"), index=False)
    summ.to_csv(meta(cfg, "size_estimate_summary.csv"))
    print("\n" + summ.round(3).to_string())
    print(f"\nTOTAL ≈ {summ.total_gb_uncompressed.sum():.1f} GB uncompressed, ≈ ${summ.total_cost_usd.sum():.0f}")
    cap = cfg["storage"]["scratch_cap_gb"]
    big = est[est.est_bytes / 1e9 > cap / 2]
    if len(big):
        print(f"\n!! {len(big)} units exceed scratch_cap/2 = {cap / 2} GB -> split MBO by role:\n{big}")


if __name__ == "__main__":
    main()
