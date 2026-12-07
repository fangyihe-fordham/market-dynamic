"""Shared helpers for the analysis stage: config, table IO, re-entrancy manifest, figure / table output,
event-level bootstrap."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
TREASURIES = ("ZT", "ZF", "ZN", "ZB")
# validated default palette, categorical slots 1/2 (same as p116.plots); 3 = appendix line
EVENT_C, CTRL_C, APPX_C = "#2a78d6", "#eb6834", "#6b6a65"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a65", "#e4e3df"


def parser(doc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="analysis.yaml")
    ap.add_argument("--force", action="store_true", help="rebuild even if outputs are up to date")
    return ap


def load_cfg(path: str | Path = "analysis.yaml") -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    cfg = yaml.safe_load(path.read_text())
    root = (path.parent / cfg.get("project_root", ".")).resolve()
    cfg["_root"] = root
    for k in ("features_dir", "meta_dir", "out_dir", "fig_dir", "table_dir"):
        cfg[f"_{k}"] = root / cfg[k]
    return cfg


def load_table(cfg: dict, name: str, columns=None) -> pd.DataFrame:
    p = cfg["_features_dir"] / name
    df = pd.read_parquet(p, columns=columns)
    if "year" in df.columns and (columns is None or "year" not in columns):
        df = df.drop(columns="year")
    for c in ("date",):
        if c in df.columns:
            df[c] = df[c].astype(str)
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
    return df


def meta(cfg: dict, name: str) -> pd.DataFrame:
    return pd.read_parquet(cfg["_meta_dir"] / name)


# ---- re-entrancy ---------------------------------------------------------------------------------
def _fingerprint(params: dict, inputs: list[Path]) -> str:
    h = hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode())
    for p in sorted(Path(x) for x in inputs):
        files = sorted(p.rglob("*")) if p.is_dir() else [p]
        for f in files:
            if f.is_file():
                st = f.stat()
                h.update(f"{f}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


class Stage:
    """Skip a module when its outputs exist and its params + input files are unchanged."""

    def __init__(self, cfg: dict, name: str, params: dict, inputs: list, outputs: list):
        self.cfg, self.name = cfg, name
        self.outputs = [Path(o) for o in outputs]
        self.fp = _fingerprint(params, [Path(i) for i in inputs])
        self.man = cfg["_out_dir"] / "_manifest" / f"{name}.json"

    def up_to_date(self) -> bool:
        if not self.man.exists() or not all(o.exists() for o in self.outputs):
            return False
        return json.loads(self.man.read_text()).get("fingerprint") == self.fp

    def done(self, **info) -> None:
        self.man.parent.mkdir(parents=True, exist_ok=True)
        self.man.write_text(json.dumps({"fingerprint": self.fp, **info}, indent=1, default=str))


def run_stage(cfg, name, params, inputs, outputs, fn, force=False):
    import sys
    # the module's own source (and this file) are inputs too: editing code re-runs the stage
    src = [Path(sys.modules[fn.__module__].__file__), Path(__file__)]
    st = Stage(cfg, name, params, list(inputs) + src, outputs)
    if not force and st.up_to_date():
        print(f"[{name}] up to date, skipped (use --force to rebuild)")
        return
    info = fn() or {}
    st.done(**info)
    print(f"[{name}] done {info if info else ''}")


# ---- outputs ---------------------------------------------------------------------------------------
def write_table(cfg: dict, df: pd.DataFrame, name: str, floatfmt: str = ".4g", index: bool = False) -> Path:
    d = cfg["_table_dir"]
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{name}.csv", index=index)
    (d / f"{name}.md").write_text(df.to_markdown(index=index, floatfmt=floatfmt) + "\n")
    return d / f"{name}.csv"


def fig_path(cfg: dict, name: str) -> Path:
    d = cfg["_fig_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.png"


def style(ax, t0=True, presser=True):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    if t0:
        ax.axvline(0, color=MUTED, linewidth=0.8, linestyle="--")
    if presser:
        ax.axvline(30, color=MUTED, linewidth=0.6, linestyle=":")


# ---- inference -----------------------------------------------------------------------------------
def event_bootstrap(mat: np.ndarray, n: int, seed: int, q=(2.5, 97.5)) -> tuple[np.ndarray, np.ndarray]:
    """mat: events x points (NaN allowed). Resample events with replacement; percentile band of the
    NaN-mean across events."""
    rng = np.random.default_rng(seed)
    e = mat.shape[0]
    idx = rng.integers(0, e, size=(n, e))
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            means = np.nanmean(mat[idx], axis=1)
            lo, hi = np.nanpercentile(means, q, axis=0)
    return lo, hi
