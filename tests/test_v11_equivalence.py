"""specs §10.6: main (full 3h input) vs bf (input truncated to the §10.5 windows) on the pilot
event day must agree to 1e-9 on min_rel [-30, 29] / sec_rel [-60, 59], NaN positions included.
Minutes/seconds whose book state is unknown in either run are excluded (and reported).
Needs the pilot raw files in data/scratch/keep/; skipped otherwise. Takes ~1-2 min."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from p116.common import load_config, to_date

ROOT = Path(__file__).resolve().parents[1]
D = to_date("2026-09-16")
KEEP = ROOT / "data/scratch/keep"
need = [KEEP / f"{D}_trades.dbn.zst", KEEP / f"{D}_mbo.dbn.zst"]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in need) or not list(KEEP.glob(f"{D}_mbp-10*.dbn.zst")),
                                reason="pilot keep files not present")

KEY = {"book_ext_minute": "min_rel", "trade_cost_minute": "min_rel", "mbo_second": "sec_rel"}


@pytest.fixture(scope="module")
def runs():
    from p116.v11 import compute_day, keep_files
    cfg = load_config(ROOT / "config.yaml")
    files = keep_files(cfg, D)
    return compute_day(cfg, D, files, mode="main"), compute_day(cfg, D, files, mode="bf")


def _compare(main, bf, table, excl):
    k = KEY[table]
    lo, hi = (-30, 29) if k == "min_rel" else (-60, 59)
    a = main[table]
    b = bf[table]
    a = a[(a[k] >= lo) & (a[k] <= hi)].set_index(["instrument_id", k]).sort_index()
    b = b[(b[k] >= lo) & (b[k] <= hi)].set_index(["instrument_id", k]).sort_index()
    assert a.index.equals(b.index), f"{table}: row sets differ"
    drop = excl(a, b)
    a, b = a[~drop], b[~drop]
    cols = [c for c in a.columns if c not in ("src",) and pd.api.types.is_numeric_dtype(a[c])]
    bad = {}
    for c in cols:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        same_nan = np.isnan(x) == np.isnan(y)
        diff = np.where(np.isnan(x) | np.isnan(y), 0.0, np.abs(x - y))
        if not same_nan.all() or diff.max(initial=0) >= 1e-9:
            bad[c] = (int((~same_nan).sum()), float(diff.max(initial=0)))
    print(f"\n{table}: compared {len(a)} rows x {len(cols)} cols; excluded (unknown state) {int(drop.sum())}")
    assert not bad, f"{table}: mismatches {bad}"
    return int(drop.sum())


def test_book_ext_main_equals_bf(runs):
    main, bf = runs
    _compare(main, bf, "book_ext_minute",
             lambda a, b: (a["sec_unknown_state"] > 0) | (b["sec_unknown_state"] > 0))


def test_trade_cost_main_equals_bf(runs):
    main, bf = runs
    _compare(main, bf, "trade_cost_minute",
             lambda a, b: (a["n_excl_nostate"] > 0) | (b["n_excl_nostate"] > 0))


def test_mbo_second_main_equals_bf(runs):
    main, bf = runs
    t0 = main["_t0"]

    def unknown(a, b):
        start = t0 + a.index.get_level_values("sec_rel").to_numpy(np.int64) * 1_000_000_000
        iid = a.index.get_level_values("instrument_id")
        fv = lambda m: np.array([m["_first_valid"].get(int(i), np.iinfo(np.int64).max) for i in iid])
        return pd.Series((start < fv(main)) | (start < fv(bf)), index=a.index)

    _compare(main, bf, "mbo_second", unknown)


def test_trade_cost_identity_on_pilot(runs):
    main, _ = runs
    p = main["_trades"]
    for h in ("1s", "5s", "60s"):
        ok = p[f"rs_{h}"].notna()
        assert ok.any()
        assert np.max(np.abs(p.loc[ok, "es"] - p.loc[ok, f"rs_{h}"] - p.loc[ok, f"pi_{h}"])) < 1e-9
