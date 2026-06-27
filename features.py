"""
Causal, within-trace feature engineering.

Every feature at local index j is a function of trace samples at indices <= j
only. This is the leakage-safety property guaranteed by the pipeline: no
window crosses a trace boundary (each trace is processed independently) and no
feature reads a future sample.
"""
from __future__ import annotations

import math

import numpy as np


def first_delta(values: np.ndarray, j: int) -> float:
    """values[j] - values[j-1]; NaN at the trace start or on a missing endpoint."""
    if j <= 0:
        return math.nan
    a, b = values[j], values[j - 1]
    if np.isnan(a) or np.isnan(b):
        return math.nan
    return float(a - b)


def rsrp_std_before(values: np.ndarray, j: int, lookback: int = 5) -> float:
    """Std of the `lookback` samples STRICTLY before j (causal). 0 if < 2 present."""
    lo = max(0, j - lookback)
    win = values[lo:j]
    win = win[~np.isnan(win)]
    if win.size >= 2:
        return float(np.std(win))
    return 0.0


def time_since_last_ho(cell_id: np.ndarray, time_sec: np.ndarray, j: int) -> float:
    """Seconds since the most recent serving-cell change at or before j-1. NaN if none."""
    for k in range(j - 1, 0, -1):
        a, b = cell_id[k], cell_id[k - 1]
        if not np.isnan(a) and not np.isnan(b) and a != b:
            return float(time_sec[j] - time_sec[k])
    return math.nan


def build_feature_vector(trace: dict, j: int, lookback: int = 5) -> dict:
    """Return the ordered causal feature dict at local index j of one trace."""
    rsrp = trace["rsrp"]
    rsrq = trace["rsrq"]
    dist = trace.get("serving_distance")
    nrx = trace["nrx_rsrp"]

    fv = {}
    fv["rsrp"] = float(rsrp[j])
    fv["rsrq"] = float(rsrq[j])
    fv["snr"] = float(trace["snr"][j])
    fv["cqi"] = float(trace["cqi"][j])
    fv["rssi"] = float(trace["rssi"][j])

    fv["rsrp_delta"] = first_delta(rsrp, j)
    fv["rsrq_delta"] = first_delta(rsrq, j)
    fv["rsrp_std_before"] = rsrp_std_before(rsrp, j, lookback)

    fv["speed"] = float(trace["speed"][j])

    if dist is not None:
        dj = dist[j]
        fv["serving_distance"] = float(dj) if not np.isnan(dj) else math.nan
        fv["serving_distance_delta"] = first_delta(dist, j)
        fv["dist_missing"] = 1.0 if np.isnan(dj) else 0.0
    else:
        fv["serving_distance"] = math.nan
        fv["serving_distance_delta"] = math.nan
        fv["dist_missing"] = 1.0

    fv["network_mode_num"] = float(trace["network_mode_num"][j])

    tslh = time_since_last_ho(trace["cell_id"], trace["time_sec"], j)
    fv["time_since_last_ho"] = tslh
    fv["tslh_missing"] = 1.0 if math.isnan(tslh) else 0.0

    nrx_p = nrx[j]
    fv["nrx_rsrp"] = float(nrx_p) if not np.isnan(nrx_p) else math.nan
    fv["nrx_rsrq"] = float(trace["nrx_rsrq"][j])
    if not np.isnan(nrx_p) and not np.isnan(rsrp[j]):
        fv["nrx_margin"] = float(nrx_p - rsrp[j])
        fv["nrx_missing"] = 0.0
    else:
        fv["nrx_margin"] = math.nan
        fv["nrx_missing"] = 1.0
    return fv
