"""ANALYSIS_PLAN 1.8: Treasury auction calendar (best effort, public FiscalData API, not Databento).

    python -m p116a.auctions --config analysis.yaml [--refresh] [--force]

Source: https://api.fiscaldata.treasury.gov  (Treasury Securities Auctions Data, `auctions_query`).
The raw download is cached in data/input/treasury_auctions.csv; later runs read the cache only
(reproducible offline). --refresh re-downloads.

A day is an "auction day" for #23 when a Note or Bond auction (incl. TIPS) closes at 01:00 PM ET.
Outputs:
  data/analysis/auction_days.parquet  date, n_coupon_1pm, terms_1pm, n_bill_1pm
  data/meta/controls.parquet          conflict_note filled with "auction_1pm:<terms>" (original kept as
                                      data/meta/controls.pre_auction.parquet)
"""
from __future__ import annotations

import json
import shutil
import urllib.request

import pandas as pd

from .common import load_cfg, meta, parser, run_stage

URL = ("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
       "?fields=auction_date,security_type,security_term,closing_time_comp,cusip,reopening"
       "&filter=auction_date:gte:2017-01-01&page%5Bsize%5D=10000")


def fetch(path) -> None:
    with urllib.request.urlopen(URL, timeout=60) as r:
        j = json.load(r)
    if j["meta"].get("total-pages", 1) != 1:
        raise RuntimeError("auction query is paginated; raise page size")
    pd.DataFrame(j["data"]).to_csv(path, index=False)


def auction_days(raw: pd.DataFrame) -> pd.DataFrame:
    one = raw.closing_time_comp.str.strip().eq("01:00 PM")
    cpn = raw[one & raw.security_type.isin(["Note", "Bond"])]
    bill = raw[one & raw.security_type.eq("Bill")]
    d = cpn.groupby("auction_date").agg(n_coupon_1pm=("cusip", "size"),
                                        terms_1pm=("security_term", lambda x: ",".join(sorted(set(x)))))
    d = d.join(bill.groupby("auction_date").size().rename("n_bill_1pm"), how="outer")
    d["n_coupon_1pm"] = d.n_coupon_1pm.fillna(0).astype(int)
    d["n_bill_1pm"] = d.n_bill_1pm.fillna(0).astype(int)
    d["terms_1pm"] = d.terms_1pm.fillna("")
    return d.reset_index().rename(columns={"auction_date": "date"})


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    cache = cfg["_root"] / "data/input/treasury_auctions.csv"
    if args.refresh or not cache.exists():
        fetch(cache)
        print(f"downloaded {cache}")
    out = cfg["_out_dir"] / "auction_days.parquet"
    ctl = cfg["_meta_dir"] / "controls.parquet"
    backup = cfg["_meta_dir"] / "controls.pre_auction.parquet"

    def fn():
        days = auction_days(pd.read_csv(cache, dtype=str))
        out.parent.mkdir(parents=True, exist_ok=True)
        days.to_parquet(out, index=False)
        if not backup.exists():
            shutil.copy2(ctl, backup)
        c = pd.read_parquet(backup)
        dd = days[days.n_coupon_1pm > 0].set_index("date").terms_1pm
        note = c.control_date.astype(str).map(dd)
        base = c.conflict_note.fillna("").astype(str)
        add = ("auction_1pm:" + note).where(note.notna(), "")
        c["conflict_note"] = (base + ";" + add).str.strip(";").replace("", None)
        c.to_parquet(ctl, index=False)
        return {"auction_days": int((days.n_coupon_1pm > 0).sum()),
                "control_rows_flagged": int(note.notna().sum()), "control_rows": len(c)}

    # controls.parquet is rewritten by this stage, so it is not an input (the backup is)
    run_stage(cfg, "auctions", {"rule": "Note/Bond 01:00 PM"}, [cache], [out], fn, args.force)


if __name__ == "__main__":
    main()
