"""
Unit tests for the deterministic core of the multi-RAT handover pipeline.

These tests pin the leakage-safe, within-trace, causal behaviour that every
downstream model and KPI relies on. They use small synthetic traces with known
oracles (no dependence on the real datasets), so they are fast and exact.

Run:  py -3.12 -m pytest tests -q
"""
import math
import numpy as np
import pytest

import dataio
import labeling
import features


# --------------------------------------------------------------------------
# Timestamp parsing
# --------------------------------------------------------------------------
def test_parse_timestamp_seconds_delta():
    t0 = dataio.parse_timestamp("2019.12.14_10.16.30")
    t1 = dataio.parse_timestamp("2019.12.14_10.16.31")
    assert t1 - t0 == pytest.approx(1.0)


def test_parse_timestamp_duplicate_seconds_equal():
    # Two rows sharing the same wall-clock second must map to the same value
    a = dataio.parse_timestamp("2017.11.30_16.48.26")
    b = dataio.parse_timestamp("2017.11.30_16.48.26")
    assert a == b


def test_parse_timestamp_minute_rollover():
    t0 = dataio.parse_timestamp("2020.01.16_07.26.59")
    t1 = dataio.parse_timestamp("2020.01.16_07.27.00")
    assert t1 - t0 == pytest.approx(1.0)


# --------------------------------------------------------------------------
# RAT tier mapping (drives inter-RAT detection)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("mode,tier", [
    ("UMTS", "3G"), ("HSUPA", "3G"), ("HSPA", "3G"), ("HSPA+", "3G"),
    ("LTE", "4G"), ("LTE-A", "4G"),
    ("5G", "5G"), ("NR", "5G"), ("5G-NR", "5G"),
])
def test_rat_tier(mode, tier):
    assert dataio.rat_tier(mode) == tier


def test_rat_tier_unknown_is_none():
    assert dataio.rat_tier("WIFI") is None
    assert dataio.rat_tier(None) is None


def test_network_mode_num_is_monotone_by_generation():
    # Ordinal encoding must increase with generation so a single split is meaningful
    vals = [dataio.network_mode_num(m) for m in ["UMTS", "HSUPA", "HSPA+", "LTE", "5G"]]
    assert vals == sorted(vals)
    assert vals[0] < vals[-1]


# --------------------------------------------------------------------------
# Handover detection: any serving-cell-id change (intra + inter-RAT)
# --------------------------------------------------------------------------
def test_detect_ho_rows_basic():
    cell = np.array([2, 2, 5, 5, 5, 7], dtype=float)
    assert labeling.detect_ho_rows(cell) == [2, 5]


def test_detect_ho_rows_ignores_nan_endpoints():
    cell = np.array([2, np.nan, 5, 5], dtype=float)
    # change 2->nan and nan->5 are NOT counted; only a clean non-nan != non-nan
    assert labeling.detect_ho_rows(cell) == []


def test_detect_ho_rows_inter_rat_counts_like_any_change():
    # cell id changes regardless of RAT; inter-RAT-ness is metadata, not the trigger
    cell = np.array([100, 100, 200, 200], dtype=float)
    assert labeling.detect_ho_rows(cell) == [2]


# --------------------------------------------------------------------------
# Pre-handover window selection (1..3 s before, closest to 2 s)
# --------------------------------------------------------------------------
def test_find_prewindow_index_picks_closest_to_two():
    # time in seconds; HO at index 5 (t=5). candidates at t=2,3,4 -> dt=3,2,1
    time_sec = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    j = labeling.find_prewindow_index(time_sec, 5, win_lo=1, win_hi=3, target=2)
    assert j == 3  # dt = 2 exactly


def test_find_prewindow_index_none_when_too_rapid():
    # all prior samples are < 1 s before the HO -> no valid window
    time_sec = np.array([4.6, 4.7, 4.8, 4.9, 5.0], dtype=float)
    j = labeling.find_prewindow_index(time_sec, 4, win_lo=1, win_hi=3, target=2)
    assert j is None


def test_find_prewindow_index_respects_upper_bound():
    # only a sample 5 s before exists -> outside [1,3] -> None
    time_sec = np.array([0.0, 5.0], dtype=float)
    j = labeling.find_prewindow_index(time_sec, 1, win_lo=1, win_hi=3, target=2)
    assert j is None


# --------------------------------------------------------------------------
# Causal signal dynamics
# --------------------------------------------------------------------------
def test_rsrp_std_before_uses_only_past():
    vals = np.array([-100, -101, -102, -103, -999], dtype=float)
    # at j=4, the std-before(5) must use indices 0..3 only, NOT index 4 (-999)
    s_excl = features.rsrp_std_before(vals, 4, lookback=5)
    assert s_excl == pytest.approx(np.std([-100, -101, -102, -103]))
    # corrupting the current/future sample must not change it
    vals2 = vals.copy(); vals2[4] = 1e9
    assert features.rsrp_std_before(vals2, 4, lookback=5) == pytest.approx(s_excl)


def test_rsrp_std_before_zero_when_insufficient():
    vals = np.array([-100, -101], dtype=float)
    assert features.rsrp_std_before(vals, 0, lookback=5) == 0.0  # no past
    assert features.rsrp_std_before(vals, 1, lookback=5) == 0.0  # only one past sample


def test_first_delta_causal_and_boundary():
    vals = np.array([-100, -97, -90], dtype=float)
    assert features.first_delta(vals, 2) == pytest.approx(7.0)
    assert math.isnan(features.first_delta(vals, 0))  # no previous sample


# --------------------------------------------------------------------------
# Ping-pong labelling (TR 36.839-inspired, tau-parameterised)
# --------------------------------------------------------------------------
def test_pingpong_dwell_return_intra():
    meta = dict(returns_to_prev_cell=1, is_inter_rat=0, dwell_time=4.0,
                num_ho_in_window=1, num_unique_cells_in_window=2)
    assert labeling.is_pingpong(meta, tau_intra=5, tau_inter=3, osc_k=3, osc_cells=2) is True


def test_pingpong_dwell_return_inter_uses_shorter_tau():
    # inter-RAT with dwell 4 s: 4 >= tau_inter(3) -> NOT a ping-pong by dwell rule
    meta = dict(returns_to_prev_cell=1, is_inter_rat=1, dwell_time=4.0,
                num_ho_in_window=1, num_unique_cells_in_window=2)
    assert labeling.is_pingpong(meta, tau_intra=5, tau_inter=3, osc_k=3, osc_cells=2) is False


def test_pingpong_oscillation_rule():
    meta = dict(returns_to_prev_cell=0, is_inter_rat=0, dwell_time=99.0,
                num_ho_in_window=3, num_unique_cells_in_window=2)
    assert labeling.is_pingpong(meta, tau_intra=5, tau_inter=3, osc_k=3, osc_cells=2) is True


def test_pingpong_negative_case():
    meta = dict(returns_to_prev_cell=0, is_inter_rat=0, dwell_time=30.0,
                num_ho_in_window=1, num_unique_cells_in_window=1)
    assert labeling.is_pingpong(meta, tau_intra=5, tau_inter=3, osc_k=3, osc_cells=2) is False


# --------------------------------------------------------------------------
# Feature vector is purely causal (never reads rows after j)
# --------------------------------------------------------------------------
def _synthetic_trace(n=12):
    rng = np.random.default_rng(0)
    return dict(
        rsrp=np.linspace(-80, -110, n),
        rsrq=np.linspace(-8, -18, n),
        snr=rng.normal(5, 2, n),
        cqi=rng.integers(0, 15, n).astype(float),
        rssi=np.linspace(-60, -95, n),
        speed=np.linspace(0, 20, n),
        serving_distance=np.linspace(100, 900, n),
        network_mode_num=np.full(n, 4.0),
        cell_id=np.array([1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3], dtype=float),
        time_sec=np.arange(n, dtype=float),
        nrx_rsrp=np.linspace(-90, -100, n),
        nrx_rsrq=np.linspace(-10, -16, n),
    )


def test_feature_vector_is_causal():
    trace = _synthetic_trace()
    j = 6
    fv = features.build_feature_vector(trace, j, lookback=5)
    # Corrupt everything strictly after j; feature vector must be identical
    trace2 = {k: v.copy() for k, v in trace.items()}
    for k, v in trace2.items():
        v[j + 1:] = 1e9
    fv2 = features.build_feature_vector(trace2, j, lookback=5)
    for k in fv:
        a, b = fv[k], fv2[k]
        assert (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b), f"feature {k} leaked future"


def test_feature_vector_boundary_start_has_nan_deltas():
    trace = _synthetic_trace()
    fv = features.build_feature_vector(trace, 0, lookback=5)
    assert math.isnan(fv["rsrp_delta"])
    assert fv["rsrp_std_before"] == 0.0


def test_feature_vector_nrx_margin_and_missing_flag():
    trace = _synthetic_trace()
    fv = features.build_feature_vector(trace, 5, lookback=5)
    assert fv["nrx_missing"] == 0
    assert fv["nrx_margin"] == pytest.approx(trace["nrx_rsrp"][5] - trace["rsrp"][5])
    # now blank the neighbour reading
    trace2 = {k: v.copy() for k, v in trace.items()}
    trace2["nrx_rsrp"][5] = np.nan
    fv2 = features.build_feature_vector(trace2, 5, lookback=5)
    assert fv2["nrx_missing"] == 1
    assert math.isnan(fv2["nrx_margin"])


def test_rich_feature_vector_is_causal():
    import features_rich as FR
    trace = _synthetic_trace()
    j = 7
    fv = FR.build_rich_vector(trace, j)
    trace2 = {k: v.copy() for k, v in trace.items()}
    for v in trace2.values():
        v[j + 1:] = 1e9
    fv2 = FR.build_rich_vector(trace2, j)
    for k in fv:
        a, b = fv[k], fv2[k]
        assert (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b), f"rich {k} leaked future"


def test_rich_feature_names_match_vector_keys():
    import features_rich as FR
    trace = _synthetic_trace()
    fv = FR.build_rich_vector(trace, 7)
    assert set(fv.keys()) == set(FR.FEATURES_RICH)


# --------------------------------------------------------------------------
# Imputation strategies: causal forward-fill (LOCF)
# --------------------------------------------------------------------------
def test_causal_ffill_carries_last_observation_forward():
    import imputation
    a = np.array([np.nan, -100.0, np.nan, np.nan, -90.0, np.nan], dtype=float)
    out = imputation.causal_ffill(a)
    assert math.isnan(out[0])                     # leading gap cannot be filled
    assert out[1] == -100.0
    assert out[2] == -100.0 and out[3] == -100.0  # carried forward
    assert out[4] == -90.0
    assert out[5] == -90.0


def test_causal_ffill_never_reads_future():
    import imputation
    a = np.array([np.nan, -100.0, np.nan, np.nan, -90.0, np.nan], dtype=float)
    out = imputation.causal_ffill(a)
    # corrupting samples strictly after index 2 must not change out[:3]
    b = a.copy(); b[3:] = 1e9
    out_b = imputation.causal_ffill(b)
    assert out_b[2] == out[2] == -100.0


def test_forward_fill_traces_is_within_trace():
    import pandas as pd
    import imputation
    df = pd.DataFrame({
        "trace_id": ["t1", "t1", "t2", "t2"],
        "rsrp": [-100.0, np.nan, np.nan, -80.0],
    })
    out = imputation.forward_fill_traces(df, cols=["rsrp"])
    assert out.loc[1, "rsrp"] == -100.0      # filled from t1's own past
    assert math.isnan(out.loc[2, "rsrp"])    # t2 leading gap NOT filled from t1
