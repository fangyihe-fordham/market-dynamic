"""Stage `qa` (specs §6): data-quality report.

    python -m p116.qa --config config.yaml [--pilot]

--pilot restricts to the pilot event(s) and writes reports/qa_report_pilot.md.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .common import base_parser, client, dir_bytes, load_config, meta, rpath
from .plots import CTRL_C, EVENT_C, INK, MUTED, SURFACE, load_table, style

TABLES = ["mbp_minute", "mbp_second", "trades_minute", "mbo_minute", "status_events", "nontrading_intervals",
          "definitions"]


def md_table(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "_(none)_\n"
    return df.to_markdown() + "\n" if hasattr(df, "to_markdown") and _has_tabulate() else "```\n" + df.to_string() + "\n```\n"


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    jobs = pd.read_parquet(meta(cfg, "jobs.parquet"))
    pins = pd.read_parquet(meta(cfg, "pins.parquet"))
    if args.pilot:
        ev_ids = {f"FOMC_{d:%Y%m%d}" for d in cfg["pilot"]["event_dates"]}
        jobs = jobs[jobs.event_id.isin(ev_ids)]
        pins = pins[pins.event_id.isin(ev_ids)]
    dates = set(map(str, jobs.date.unique()))
    out = rpath(cfg, "reports/qa_report_pilot.md" if args.pilot else "reports/qa_report.md")
    figdir = rpath(cfg, "reports/figures/pilot" if args.pilot else "reports/figures/full")
    figdir.mkdir(parents=True, exist_ok=True)
    L = []
    w = L.append
    w(f"# QA report{' (pilot)' if args.pilot else ''}\n")

    # 1 completion
    dl = pd.read_csv(rpath(cfg, "logs/download_log.csv"), dtype={"date": str})
    dl = dl[dl.date.isin(dates)]
    last = dl.sort_values("ts_start").groupby(["date", "schema"]).tail(1)
    last["year"] = last.date.str[:4]
    w("## 1. 下载完成率（每 unit 最后一次状态）\n")
    w(md_table(pd.crosstab([last.year, last.schema], last.status)))
    expected = len(jobs[["date", "schema"]].drop_duplicates())
    w(f"\nunit 总数 {expected}，已有记录 {len(last)}，done {int((last.status == 'done').sum())}。\n")
    errs = last[last.status.isin(["error", "skip"])]
    if len(errs):
        w("\n错误 unit：\n")
        w(md_table(errs[["date", "schema", "status", "error_msg"]].reset_index(drop=True)))

    # 2 sizes
    w("\n## 2. 体量\n")
    done = dl[dl.status == "done"]
    w(f"- 实际下载（压缩后文件）：{done.file_bytes.sum() / 1e9:.3f} GB；get_billable_size 估算（未压缩）："
      f"{done.est_bytes.sum() / 1e9:.3f} GB；比值 {done.file_bytes.sum() / max(done.est_bytes.sum(), 1):.3f}\n")
    w(f"- 单 unit 最大文件：{done.file_bytes.max() / 1e9:.3f} GB（{done.loc[done.file_bytes.idxmax(), ['date', 'schema']].tolist() if len(done) else ''}）\n")
    w(f"- 内存峰值（进程 RSS）：{dl.peak_rss_mb.max()} MB\n")
    w(f"- features 目录：{dir_bytes(rpath(cfg, 'data/features')) / 1e9:.3f} GB；scratch 当前：{dir_bytes(rpath(cfg, 'data/scratch')) / 1e9:.3f} GB\n")
    stats_f = rpath(cfg, "logs/run_stats.jsonl")
    if stats_f.exists():
        rs = [json.loads(x) for x in stats_f.read_text().splitlines() if x.strip()]
        w(f"- scratch 峰值（各次运行）：{[r.get('peak_scratch_gb') for r in rs]} GB\n")

    # 3 dataset condition
    w("\n## 3. Databento dataset condition（degraded / missing ∩ jobs 日期）\n")
    try:
        cond = pd.DataFrame(client().metadata.get_dataset_condition(
            dataset=cfg["dataset"], start_date=min(dates), end_date=max(dates)))
        bad = cond[cond.condition != "available"]
        hit = bad[bad.date.isin(dates)]
        w(f"样本期内非 available 日期 {len(bad)} 个；与 jobs 相交 {len(hit)} 个。\n")
        w(md_table(hit.reset_index(drop=True)))
    except Exception as e:
        w(f"_get_dataset_condition 失败：{e}_\n")

    # 4 side none share
    tr = load_table(cfg, "trades_minute")
    if len(tr):
        tr = tr[tr.date.astype(str).isin(dates)].drop_duplicates(["date", "instrument_id", "min_rel"])
        g = tr.groupby("role")[["vol_buy", "vol_sell", "vol_side_none"]].sum()
        g["side_none_share"] = g.vol_side_none / g.sum(axis=1)
        w("\n## 4. 各 role 的 vol_side_none 占比\n")
        w(md_table(g.round(4)))

    # 5 latency figure
    mb = load_table(cfg, "mbp_minute")
    if len(mb):
        mb = mb[mb.date.astype(str).isin(dates)]
        sub = mb[(mb.min_rel >= -5) & (mb.min_rel <= 5)]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE, sharex=True)
        for ax, col, lab in zip(axes, ["lat_med_us", "lat_p99_us"], ["median", "p99"]):
            style(ax)
            for typ, c, name in [("control", CTRL_C, "Control days"), ("event", EVENT_C, "Event day")]:
                s = sub[sub.day_type == typ].groupby("min_rel")[col].median()
                ax.plot(s.index, s.values, color=c, linewidth=2, marker="o", markersize=4, label=name)
            ax.set_title(f"ts_recv − ts_event, {lab} (µs)", color=INK, fontsize=10, loc="left")
            ax.set_xlabel("Minutes relative to 14:00 ET", color=INK, fontsize=9)
        axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
        fig.tight_layout()
        fig.savefig(figdir / "latency_pm5min.png", dpi=130, facecolor=SURFACE)
        plt.close(fig)
        w("\n## 5. 延迟 [−5, +5] 分钟（各合约中位数）\n")
        w(f"![latency]({figdir.relative_to(out.parent).as_posix()}/latency_pm5min.png)\n")
        w(md_table(sub.groupby(["day_type", "min_rel"])[["lat_med_us", "lat_p99_us"]].median().unstack(0).round(0)))

    # 6 VL
    q = pd.read_csv(rpath(cfg, "logs/quality_log.csv"), dtype={"date": str}) if rpath(cfg, "logs/quality_log.csv").exists() else pd.DataFrame()
    w("\n## 6. Velocity Logic 事件\n")
    if len(q) and "n_vl_events" in q:
        q = q[q.date.isin(dates)]
        vl = q[q.n_vl_events.fillna(0) > 0][["date", "raw_symbol", "n_vl_events", "sec_vl"]]
        w(md_table(vl.reset_index(drop=True)))
        w("\n### 质量日志 warning\n")
        w(md_table(q[q.warn.astype("string").fillna("") != ""][["date", "schema", "raw_symbol", "warn"]].reset_index(drop=True)))

    # 7 controls
    k = cfg["controls"]["k"]
    w(f"\n## 7. n_controls < {k} 的 (event, role)\n")
    w(md_table(pins[pins.n_controls < k][["event_id", "role", "pinned_raw_symbol", "n_controls", "note"]].reset_index(drop=True)))

    # 8 missing rates
    w("\n## 8. 各特征表各列缺失率\n")
    for t in TABLES:
        df = load_table(cfg, t)
        if df.empty:
            w(f"\n**{t}**: no data\n")
            continue
        df = df[df.date.astype(str).isin(dates)]
        miss = df.isna().mean()
        miss = miss[miss > 0].sort_values(ascending=False)
        w(f"\n**{t}** ({len(df):,} rows)：" + ("无缺失\n" if miss.empty else "\n"))
        if len(miss):
            w(md_table(miss.round(4).to_frame("missing_rate")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
