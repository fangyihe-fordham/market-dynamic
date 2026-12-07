"""ANALYSIS_PLAN Phase 5: robustness helpers on synthetic panels."""
import numpy as np
import pandas as pd
import pytest

from p116a import robust as rb


def _panel(levels: dict, mins=(-2, -1), role="ES", aucs=None, syms=None):
    """levels: {control_rank: level}; rank 0 = event day."""
    rows = []
    for rank, lv in levels.items():
        for m in mins:
            rows.append({"event_id": "E1", "role": role, "day_type": "event" if rank == 0 else "control",
                         "control_rank": rank, "min_rel": m, "depth_L1_tw": float(lv),
                         "auction_1pm": (aucs or {}).get(rank, 0), "raw_symbol": (syms or {}).get(rank, "ESZ5"),
                         "nt_flag": 0, "lat_p99_us": 1.0})
    return pd.DataFrame(rows)


def test_pick_controls_first_k_then_auction_filter():
    p = _panel({0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1}, aucs={1: 1, 4: 1})
    assert sorted(rb.pick_controls(p, k=3, ctrl_set="incl").control_rank.unique()) == [0, 1, 2, 3]
    assert sorted(rb.pick_controls(p, k=3, ctrl_set="excl").control_rank.unique()) == [0, 2, 3]
    assert sorted(rb.pick_controls(p, k=5, ctrl_set="excl").control_rank.unique()) == [0, 2, 3, 5]


def test_abn_matrix_log_and_raw_with_k_rule():
    p = _panel({0: 2.0, 1: 1.0, 2: 3.0})
    lg = rb.abn_matrix(p, "depth_L1_tw", kmin=2, log=True)
    assert lg.loc["E1", -1] == pytest.approx(np.log(2.0) - np.log(2.0))
    raw = rb.abn_matrix(_panel({0: 5.0, 1: 1.0, 2: 3.0}), "depth_L1_tw", kmin=2, log=False)
    assert raw.loc["E1", -2] == pytest.approx(3.0)
    assert rb.abn_matrix(p, "depth_L1_tw", kmin=3, log=True).isna().all().all()


def test_latency_mask_uses_control_quantile_per_role():
    p = _panel({0: 1, 1: 1, 2: 1}, mins=range(100))
    p.loc[p.day_type == "control", "lat_p99_us"] = np.tile(np.arange(100.0), 2)
    p.loc[(p.day_type == "event") & (p.min_rel == 5), "lat_p99_us"] = 1e6
    m = rb.latency_mask(p, q=0.99)
    ev = p[m & (p.day_type == "event")]
    assert ev.min_rel.tolist() == [5]


def test_same_contract_requires_every_control_on_the_event_symbol():
    a = _panel({0: 1, 1: 1, 2: 1})
    b = _panel({0: 1, 1: 1, 2: 1}, syms={2: "ESH6"}).assign(event_id="E2")
    s = rb.same_contract(pd.concat([a, b]))
    assert s.loc[("E1", "ES")] and not s.loc[("E2", "ES")]


def test_nt_pairs_any_day_flags_the_event_role():
    p = _panel({0: 1, 1: 1, 2: 1})
    p.loc[(p.control_rank == 2) & (p.min_rel == -1), "nt_flag"] = 1
    assert rb.nt_pairs(p) == {("E1", "ES")}


def test_rebase_changes_baseline_window():
    p = _panel({0: 1.0}, mins=range(-90, 0))
    p.loc[p.min_rel >= -60, "depth_L1_tw"] = 2.0
    out = rb.rebase(p, "depth_L1_tw", (-90, -61))
    assert out.loc[out.min_rel == -1, "depth_L1_tw_bn"].iloc[0] == pytest.approx(2.0)


# ---- 5.7 / 5.8 ------------------------------------------------------------------------------------------
def test_placebo_relabels_rank1_as_event_and_drops_true_event():
    p = _panel({0: 9.0, 1: 2.0, 2: 1.0, 3: 3.0})
    q = rb.as_placebo(p)
    assert set(q.control_rank) == {1, 2, 3}
    assert q.loc[q.day_type == "event", "control_rank"].unique().tolist() == [1]
    lg = rb.abn_matrix(q, "depth_L1_tw", kmin=2, log=True)
    assert lg.loc["E1", -1] == pytest.approx(np.log(2.0) - np.log(2.0))


def test_boot_p_matches_ci_logic():
    v = np.full(30, 5.0) + np.random.default_rng(0).normal(size=30)
    assert rb.boot_p(v, n=2000, seed=1) == pytest.approx(1 / 2000)  # no draw crosses 0 -> floor 1/n
    w = np.random.default_rng(1).normal(size=30)
    assert 0.05 < rb.boot_p(w - w.mean(), n=2000, seed=1) <= 1.0


def test_holm_adjustment():
    adj = rb.holm([0.01, 0.04, 0.03, 0.20])
    # sorted 0.01, 0.03, 0.04, 0.20 -> 0.04, 0.09, 0.09 (monotone), 0.20
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.20])
    assert rb.holm([np.nan, 0.01]) == pytest.approx([np.nan, 0.01], nan_ok=True)


def test_placebo_with_per_event_rank():
    p = _panel({0: 9.0, 1: 2.0, 2: 1.0, 3: 3.0}, aucs={1: 1})
    q = rb.as_placebo(p, pd.Series({"E1": 2}))
    assert q.loc[q.day_type == "event", "control_rank"].unique().tolist() == [2]
    assert sorted(q.loc[q.day_type == "control", "control_rank"].unique()) == [1, 3]


def test_pseudo_rank_nearest_and_farthest_non_auction():
    p = _panel({0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1}, aucs={1: 1, 5: 1})
    assert rb.pseudo_rank(p, "first_noauc").to_dict() == {"E1": 2}
    assert rb.pseudo_rank(p, "last_noauc").to_dict() == {"E1": 4}
    assert rb.pseudo_rank(p, "last").to_dict() == {"E1": 5}
