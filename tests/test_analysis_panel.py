"""ANALYSIS_PLAN §0.2 rules, one test each, on synthetic data (Phase 1.1 / 1.2)."""
import numpy as np
import pandas as pd
import pytest

from p116a import abnormal as ab
from p116a import panel as pn


def day(role="ES", event="E1", day_type="event", rank=0, mins=range(-90, 90), **cols):
    n = len(list(mins))
    df = pd.DataFrame({"event_id": event, "role": role, "day_type": day_type, "control_rank": rank,
                       "date": f"d{rank}", "min_rel": list(mins)})
    for k, v in cols.items():
        df[k] = v if np.ndim(v) else np.full(n, v, dtype=float)
    return df


# ---- rule 1: baseline standardisation ---------------------------------------------------------
def test_baseline_normalize_divides_by_pre_event_mean_per_day():
    a = day(depth_L1_tw=10.0)
    a.loc[a.min_rel == 0, "depth_L1_tw"] = 5.0
    a.loc[a.min_rel == -70, "depth_L1_tw"] = 1000.0  # outside [-60, -31]: must not enter the base
    b = day(day_type="control", rank=1, depth_L1_tw=4.0)
    out = pn.baseline_normalize(pd.concat([a, b]), ["depth_L1_tw"], (-60, -31))
    ev = out[out.day_type == "event"].set_index("min_rel")
    assert ev.loc[0, "depth_L1_tw_bn"] == pytest.approx(0.5)
    assert ev.loc[-40, "depth_L1_tw_bn"] == pytest.approx(1.0)
    ct = out[out.day_type == "control"].set_index("min_rel")
    assert ct.loc[0, "depth_L1_tw_bn"] == pytest.approx(1.0)


def test_baseline_normalize_nan_when_base_missing_or_zero():
    a = day(depth_L1_tw=0.0)
    out = pn.baseline_normalize(a, ["depth_L1_tw"], (-60, -31))
    assert out.depth_L1_tw_bn.isna().all()


# ---- rule 2: exfill cancel ratio + denominator threshold --------------------------------------
def test_exfill_cancel_ratio_and_threshold():
    df = day(mins=[0, 1], n_cancel=[30.0, 30.0], n_cancel_fillrel=[10.0, 10.0], n_add=[40.0, 19.0],
             cancel_add_ratio=[0.75, 1.5], cancel_add_ratio_qty=[0.7, 1.4],
             fleeting_share_100ms=[0.2, 0.3], fleeting_share_200ms=[0.3, 0.4], fleeting_share_1000ms=[0.4, 0.5])
    out = pn.cancel_ratios(df, min_n_add=20).set_index("min_rel")
    assert out.loc[0, "car_x"] == pytest.approx(0.5)
    for c in ("car_x", "cancel_add_ratio", "cancel_add_ratio_qty", "fleeting_share_100ms",
              "fleeting_share_200ms", "fleeting_share_1000ms"):
        assert np.isnan(out.loc[1, c]), c
    assert out.loc[0, "fleeting_share_100ms"] == pytest.approx(0.2)


# ---- rule 3: ZQ depth in logs -------------------------------------------------------------------
def test_log_depth_columns():
    df = day(role="ZQ0", mins=[0, 1], depth_L1_tw=[np.e, 0.0])
    out = pn.log_depth(df, ["depth_L1_tw"]).set_index("min_rel")
    assert out.loc[0, "ln_depth_L1_tw"] == pytest.approx(1.0)
    assert np.isnan(out.loc[1, "ln_depth_L1_tw"])


# ---- rule 4: forward fill of end-of-period values within (day, role) ----------------------------
def test_ffill_within_day_role_and_flag():
    a = day(mins=[0, 1, 2], mid_eom=[np.nan, 100.0, np.nan], spread_ticks_eom=[np.nan, 1.0, np.nan])
    b = day(day_type="control", rank=1, mins=[0, 1, 2], mid_eom=[np.nan, 50.0, 51.0],
            spread_ticks_eom=[np.nan, 1.0, 1.0])
    out = pn.ffill_end_values(pd.concat([b, a]), ["mid_eom", "spread_ticks_eom"], "min_rel")
    ev = out[out.day_type == "event"].set_index("min_rel")
    assert ev.loc[2, "mid_eom"] == 100.0 and ev.loc[2, "ffilled"] == 1
    assert np.isnan(ev.loc[0, "mid_eom"]) and ev.loc[0, "ffilled"] == 0  # leading NaN stays (no carry across days)
    assert ev.loc[1, "ffilled"] == 0
    ct = out[out.day_type == "control"].set_index("min_rel")
    assert ct.loc[2, "mid_eom"] == 51.0 and ct.loc[2, "ffilled"] == 0


# ---- rule 5: treasuries -------------------------------------------------------------------------
def test_treasury_depth_cut_after_50():
    zn = day(role="ZN", mins=[50, 51], depth_L1_tw=1.0, spread_ticks_tw=1.0)
    es = day(role="ES", mins=[50, 51], depth_L1_tw=1.0, spread_ticks_tw=1.0)
    out = pn.treasury_depth_cut(pd.concat([zn, es]), ["ZT", "ZF", "ZN", "ZB"], ["depth_L1_tw"], 50)
    z = out[out.role == "ZN"].set_index("min_rel")
    assert z.loc[50, "depth_L1_tw"] == 1.0 and np.isnan(z.loc[51, "depth_L1_tw"])
    assert z.loc[51, "spread_ticks_tw"] == 1.0
    assert out[(out.role == "ES") & (out.min_rel == 51)].depth_L1_tw.iloc[0] == 1.0


# ---- rule 6: spread excess over one tick --------------------------------------------------------
def test_spread_excess():
    df = day(mins=[0, 1, 2, 3], spread_ticks_tw=[1.0, 1.5, np.nan, 0.98])
    out = pn.spread_excess(df).set_index("min_rel")
    assert out.loc[0, "spread_x_tw"] == 0.0
    assert out.loc[1, "spread_x_tw"] == pytest.approx(0.5)
    assert np.isnan(out.loc[2, "spread_x_tw"])
    assert out.loc[3, "spread_x_tw"] == 0.0


# ---- rule 7: non-trading flag -------------------------------------------------------------------
def test_nontrading_flag():
    df = day(mins=[0, 1], sec_nontrading=[0.0, 3.0])
    out = pn.nontrading_flag(df).set_index("min_rel")
    assert out.loc[0, "nt_flag"] == 0 and out.loc[1, "nt_flag"] == 1


# ---- second panel uses the minute baseline -------------------------------------------------------
def test_second_panel_normalised_by_minute_baseline():
    base = pd.DataFrame({"event_id": ["E1"], "role": ["ES"], "day_type": ["event"], "control_rank": [0],
                         "depth_L1_tw_base": [8.0]})
    sec = pd.DataFrame({"event_id": "E1", "role": "ES", "day_type": "event", "control_rank": 0,
                        "sec_rel": [0, 1], "depth_L1_tw": [4.0, 8.0]})
    out = pn.attach_minute_base(sec, base, ["depth_L1_tw"]).set_index("sec_rel")
    assert out.loc[0, "depth_L1_tw_bn"] == pytest.approx(0.5)
    assert out.loc[1, "depth_L1_tw_bn"] == pytest.approx(1.0)


# ---- 1.2 abnormal ------------------------------------------------------------------------------
def three_controls(role="ES", ev=2.0, ctrl=(1.0, 1.0, 1.0), col="depth_L1_tw_bn", mins=(0,)):
    parts = [day(role=role, mins=list(mins), **{col: ev})]
    for k, v in enumerate(ctrl, 1):
        parts.append(day(role=role, day_type="control", rank=k, mins=list(mins), **{col: v}))
    return pd.concat(parts, ignore_index=True)


def test_abnormal_log_and_raw():
    p = three_controls(ev=2.0, ctrl=(1.0, 2.0, 3.0))
    out = ab.abnormal(p, ["depth_L1_tw_bn"], key="min_rel", min_controls=3, log_vars={"depth_L1_tw_bn"})
    r = out.iloc[0]
    assert r.abnl_depth_L1_tw_bn == pytest.approx(np.log(2.0) - np.log(2.0))
    assert r.abn_depth_L1_tw_bn == pytest.approx(0.0)
    assert r.k_used == 3


def test_abnormal_nan_when_fewer_than_min_controls():
    p = three_controls(ctrl=(1.0, 1.0))
    out = ab.abnormal(p, ["depth_L1_tw_bn"], key="min_rel", min_controls=3, log_vars={"depth_L1_tw_bn"})
    assert out.k_used.iloc[0] == 2
    assert np.isnan(out.abnl_depth_L1_tw_bn.iloc[0]) and np.isnan(out.abn_depth_L1_tw_bn.iloc[0])


def test_abnormal_zq_depth_raw_is_log_difference():
    p = three_controls(role="ZQ0", ev=np.e ** 2, ctrl=(np.e, np.e, np.e), col="depth_L1_tw")
    out = ab.abnormal(p, ["depth_L1_tw"], key="min_rel", min_controls=3, log_vars={"depth_L1_tw"},
                      zq_roles=["ZQ0", "ZQ1"], depth_vars={"depth_L1_tw"})
    assert out.abn_depth_L1_tw.iloc[0] == pytest.approx(1.0)


def test_abnormal_treasury_auction_window_nan():
    p = three_controls(role="ZN", mins=(-66, -65, -60, -55, -54), col="spread_ticks_tw")
    out = ab.abnormal(p, ["spread_ticks_tw"], key="min_rel", min_controls=3, log_vars=set(),
                      treasury_roles=["ZN"], auction_win=(-65, -55)).set_index("min_rel")
    assert out.loc[-66, "abn_spread_ticks_tw"] == pytest.approx(1.0)
    assert out.loc[-54, "abn_spread_ticks_tw"] == pytest.approx(1.0)
    for m in (-65, -60, -55):
        assert np.isnan(out.loc[m, "abn_spread_ticks_tw"])


def test_abnormal_control_mean_skips_missing_control_values():
    p = three_controls(ctrl=(1.0, np.nan, 3.0), col="spread_ticks_tw")
    out = ab.abnormal(p, ["spread_ticks_tw"], key="min_rel", min_controls=3, log_vars=set())
    assert out.abn_spread_ticks_tw.iloc[0] == pytest.approx(0.0)  # 2 - mean(1, 3)


# ---- Gate A (#40): incl / excl control sets ------------------------------------------------------
def with_auction(p, flags):
    """flags: auction_1pm per control_rank 1..K (event day is never an auction day)."""
    p = p.copy()
    p["auction_1pm"] = p.control_rank.map({0: 0, **{k: f for k, f in enumerate(flags, 1)}}).astype("int8")
    return p


def test_excl_uses_only_non_auction_controls():
    p = with_auction(three_controls(ev=2.0, ctrl=(1.0, 5.0, 3.0), col="spread_ticks_tw"), [0, 1, 0])
    out = ab.abnormal_sets(p, ["spread_ticks_tw"], key="min_rel", min_controls={"incl": 3, "excl": 1},
                           log_vars=set())
    inc = out[out.ctrl_set == "incl"].iloc[0]
    exc = out[out.ctrl_set == "excl"].iloc[0]
    assert inc.abn_spread_ticks_tw == pytest.approx(2.0 - 3.0)
    assert exc.abn_spread_ticks_tw == pytest.approx(2.0 - 2.0)  # mean(1, 3)
    assert inc.k_used == 3 and exc.k_used == 2


def test_excl_threshold_applies_to_non_auction_count():
    p = with_auction(three_controls(ctrl=(1.0, 1.0, 1.0), col="spread_ticks_tw"), [1, 1, 0])
    out = ab.abnormal_sets(p, ["spread_ticks_tw"], key="min_rel", min_controls={"incl": 3, "excl": 2},
                           log_vars=set())
    exc = out[out.ctrl_set == "excl"].iloc[0]
    assert exc.k_used == 1 and np.isnan(exc.abn_spread_ticks_tw)


def test_treasury_auction_nan_only_in_incl():
    p = with_auction(three_controls(role="ZN", mins=(-60, -54), col="spread_ticks_tw"), [0, 0, 0])
    out = ab.abnormal_sets(p, ["spread_ticks_tw"], key="min_rel", min_controls={"incl": 3, "excl": 1},
                           log_vars=set(), treasury_roles=["ZN"], auction_win=(-65, -55))
    inc = out[out.ctrl_set == "incl"].set_index("min_rel")
    exc = out[out.ctrl_set == "excl"].set_index("min_rel")
    assert np.isnan(inc.loc[-60, "abn_spread_ticks_tw"])
    assert exc.loc[-60, "abn_spread_ticks_tw"] == pytest.approx(1.0)
