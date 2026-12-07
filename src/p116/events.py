"""Stage `events` (specs §3): normalize the teammate FOMC CSV into data/meta/events.parquet
and cross-check against the Fed official calendar.

    python -m p116.events --config config.yaml

Inputs: every *.csv in data/input/ except exclude_dates.csv (teammate files).
Fed calendar: fetched from federalreserve.gov (current page + historical pages for
years not on it), cached to data/meta/fed_calendar.csv; if fetching fails the cache
is used.

Deviation (PLAN.md Open issues): the teammate file (Fed-Scraper meeting_dates.csv)
ends 2023-07-26 and has no `unscheduled` column. Statement dates on the Fed
calendar but missing from the teammate file are added (source='fed'); teammate
dates that are not scheduled Fed meetings get unscheduled=True.
"""
from __future__ import annotations

import datetime as dt
import html
import re
import urllib.request
from pathlib import Path

import pandas as pd

from .common import base_parser, et_to_utc_ns, load_config, meta, rpath, write_parquet

FED_CURRENT = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FED_HIST = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm"
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


# ------------------------------------------------------------------ teammate CSV
def detect_date_column(df: pd.DataFrame) -> str:
    for c in df.columns:
        if "date" in c.lower() or "日期" in c:
            return c
    for c in df.columns:
        parsed = pd.to_datetime(df[c], errors="coerce")
        if parsed.notna().mean() > 0.9:
            return c
    raise ValueError(f"no date column found in {list(df.columns)}")


def statement_dates(dates: pd.Series) -> pd.DatetimeIndex:
    """Collapse multi-day meetings (consecutive days) to the last day = statement day."""
    d = pd.DatetimeIndex(pd.to_datetime(dates, errors="coerce").dropna().dt.normalize().unique()).sort_values()
    return pd.DatetimeIndex([x for i, x in enumerate(d) if i == len(d) - 1 or (d[i + 1] - x).days > 1])


# ------------------------------------------------------------------ Fed calendar
def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research data pipeline)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def _stmt_date(year: int, month_txt: str, days_txt: str) -> dt.date:
    months = [MONTHS[m.strip()[:3].lower()] for m in month_txt.split("/")]
    days = [int(x) for x in re.findall(r"\d+", days_txt)]
    return dt.date(year, months[-1], days[-1])


def parse_fed_current(t: str) -> list[dict]:
    rows = []
    parts = re.split(r'<h4><a id="\d+">(\d{4}) FOMC Meetings', t)
    for i in range(1, len(parts), 2):
        y, body = int(parts[i]), parts[i + 1]
        for m, d in re.findall(r'fomc-meeting__month[^>]*><strong>([^<]+)</strong>.*?fomc-meeting__date[^>]*>([^<]+)<',
                               body, re.S):
            d = html.unescape(d).strip()
            note = "notation vote" if "notation" in d else ("unscheduled" if "unscheduled" in d else
                                                             ("cancelled" if "cancel" in d else ""))
            rows.append({"date": _stmt_date(y, m, d.split("(")[0]), "fed_label": f"{m.strip()} {d}",
                         "scheduled": note == "", "note": note, "fed_sep": "*" in d})
    return rows


def parse_fed_hist(t: str, y: int) -> list[dict]:
    rows = []
    for h in re.findall(r"<h5[^>]*>\s*([^<]*Meeting - \d{4})\s*</h5>", t):
        h = html.unescape(h).strip()
        m = re.match(r"([A-Za-z/]+)\s+([\d\-]+)\s*(\(([^)]*)\))?\s*Meeting", h)
        if not m:
            continue
        note = (m.group(4) or "").lower()
        rows.append({"date": _stmt_date(y, m.group(1), m.group(2)), "fed_label": h,
                     "scheduled": note == "", "note": note, "fed_sep": pd.NA})
    return rows


def fed_calendar(cfg: dict) -> pd.DataFrame:
    cache = meta(cfg, "fed_calendar.csv")
    try:
        rows = parse_fed_current(_get(FED_CURRENT))
        have = {r["date"].year for r in rows}
        for y in range(cfg["sample"]["start"].year, cfg["sample"]["end"].year + 1):
            if y not in have:
                rows += parse_fed_hist(_get(FED_HIST.format(y=y)), y)
        fed = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
        fed.to_csv(cache, index=False)
        print(f"Fed calendar fetched: {len(fed)} rows, years {fed.date.min().year}-{fed.date.max().year}")
    except Exception as e:  # network down -> cache
        if not cache.exists():
            print(f"!! Fed calendar fetch failed ({e}) and no cache. 请人工核对 {FED_CURRENT}")
            return pd.DataFrame(columns=["date", "fed_label", "scheduled", "note", "fed_sep"])
        print(f"!! Fed calendar fetch failed ({e}); using cache {cache}")
        fed = pd.read_csv(cache, parse_dates=["date"])
        fed["date"] = fed["date"].dt.date
    return fed


# ------------------------------------------------------------------ main
def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    out = meta(cfg, "events.parquet")
    inputs = sorted(p for p in rpath(cfg, "data/input").glob("*.csv") if p.name != "exclude_dates.csv")
    if not inputs:
        raise SystemExit("data/input/ 里没有事件 CSV")

    team = []
    for p in inputs:
        raw = pd.read_csv(p)
        col = detect_date_column(raw)
        print(f"[{p.name}] 识别到日期列: '{col}'  (rows={len(raw)}) —— 请确认")
        raw["_d"] = pd.to_datetime(raw[col], errors="coerce").dt.normalize()
        sd = statement_dates(raw[col])
        keep = raw[raw["_d"].isin(sd)].drop_duplicates("_d", keep="last")
        keep = keep.rename(columns={c: f"src_{c}" for c in raw.columns if c != "_d"})
        keep["src_file"] = p.name
        team.append(keep)
    team = pd.concat(team, ignore_index=True).drop_duplicates("_d", keep="first")
    team["date"] = team.pop("_d").dt.date
    has_unsched_col = any("unscheduled" in c.lower() for c in team.columns)

    fed = fed_calendar(cfg)
    fed_years = {d.year for d in fed["date"]}
    fed_sched = fed[fed["scheduled"]]
    team_last = max(team["date"])

    ev = team.merge(fed_sched[["date", "fed_label", "fed_sep"]], on="date", how="outer", indicator=True)
    ev["source"] = ev["_merge"].map({"both": "both", "left_only": "teammate", "right_only": "fed"}).astype(str)
    ev = ev.drop(columns="_merge")
    ev = ev[ev["date"] <= dt.date.today()].copy()
    ev = ev[ev["date"] >= dt.date(cfg["sample"]["start"].year - 1, 1, 1)].sort_values("date").reset_index(drop=True)

    if has_unsched_col:
        c = [c for c in ev.columns if "unscheduled" in c.lower()][0]
        ev["unscheduled"] = ev[c].fillna(False).astype(bool)
    else:
        ev["unscheduled"] = (ev["source"] == "teammate") & ev["date"].map(lambda d: d.year in fed_years)
    ev["event_id"] = ev["date"].map(lambda d: f"FOMC_{d:%Y%m%d}")
    ev["t0_utc_ns"] = ev["date"].map(lambda d: et_to_utc_ns(d, cfg["event_clock"], cfg["tz"])).astype("int64")
    ev["has_sep"] = ev["date"].map(lambda d: d.month in (3, 6, 9, 12))
    ev["has_presser"] = ev["date"].map(lambda d: d >= dt.date(2019, 1, 1)) | ev["has_sep"]
    ev["t_presser_utc_ns"] = pd.array(
        [et_to_utc_ns(d, cfg["presser_clock"], cfg["tz"]) if p else None
         for d, p in zip(ev["date"], ev["has_presser"])], dtype="Int64")
    s0, s1 = cfg["sample"]["start"], cfg["sample"]["end"]
    ev["in_sample"] = ev["date"].map(lambda d: s0 <= d <= s1) & ~ev["unscheduled"]
    first = ["event_id", "date", "t0_utc_ns", "t_presser_utc_ns", "has_sep", "has_presser", "unscheduled",
             "in_sample", "source", "fed_label", "fed_sep"]
    ev = ev[first + [c for c in ev.columns if c not in first]]

    # ---------------- checks (warn only, never drop)
    lines = []
    w = lines.append
    w(f"teammate file(s): {[p.name for p in inputs]}; last teammate date = {team_last}")
    if not has_unsched_col:
        w("!! 原表没有 unscheduled 列：unscheduled = 不在 Fed 官方 scheduled 列表里的 teammate 日期（需人工确认）")
    w("\n每年 scheduled 事件数（样本期内）:")
    sc = ev[~ev["unscheduled"]]
    for y, n in sc.groupby(sc["date"].map(lambda d: d.year)).size().items():
        if s0.year <= y <= s1.year:
            w(f"  {y}: {n}" + ("" if n == 8 else "   <-- ≠ 8"))
    nw = sc[sc["date"].map(lambda d: d.weekday() != 2) & sc["in_sample"]]
    w(f"\n非周三的 scheduled 日期: {[str(d) for d in nw['date']]}")
    w(f"\nunscheduled: {[str(d) for d in ev.loc[ev['unscheduled'], 'date']]}")
    in_fed_range = ev["date"].map(lambda d: d.year in fed_years)
    w(f"\n只在 Fed 日历、不在组员表（补入, source=fed）: {[str(d) for d in ev.loc[ev.source == 'fed', 'date']]}")
    w(f"只在组员表、不在 Fed scheduled 列表: {[str(d) for d in ev.loc[(ev.source == 'teammate') & in_fed_range, 'date']]}")
    sep_mis = ev[ev["fed_sep"].notna() & (ev["fed_sep"].astype('boolean') != ev["has_sep"])]
    w(f"has_sep(月份规则) 与 Fed 日历星号(SEP) 不一致: {[str(d) for d in sep_mis['date']]}")
    other = fed[~fed["scheduled"]]
    w(f"Fed 日历中的非常规条目: {[(str(r.date), r.note) for r in other.itertuples()]}")
    ins = ev[ev["in_sample"]]
    w(f"\nin-sample 事件数: {len(ins)}  ({ins['date'].min()} … {ins['date'].max()})")
    txt = "\n".join(lines)
    print(txt)
    meta(cfg, "events_check.txt").write_text(txt + "\n")

    write_parquet(ev, out)
    print(f"\nwrote {out} ({len(ev)} rows)")


if __name__ == "__main__":
    main()
