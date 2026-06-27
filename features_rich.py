"""
Reduction-style rich feature set: a causal time-series-to-tabular reduction that
feeds the model the past values of each radio signal at several lags and rolling
windows ("lags at several frequencies").

For each radio signal we add lags at several offsets (0 ... 8 samples) and rolling
mean/std/slope over several windows (multiple time scales), all causal and
within-trace. Mobility/context features are kept. This turns the base engineered
vector into the richer reduction vector that the gradient-boosted winner exploits.
"""
from __future__ import annotations

import math

import numpy as np

import features as F

SIGNALS = ["rsrp", "rsrq", "snr", "cqi", "nrx_rsrp", "nrx_margin"]
LAGS = [0, 1, 2, 3, 5, 8]          # samples back (~seconds); several frequencies
WINDOWS = [3, 5, 8]                  # rolling-stat windows
SLOPE_WIN = 5

CONTEXT = ["speed", "serving_distance", "serving_distance_delta", "dist_missing",
           "network_mode_num", "nrx_missing", "time_since_last_ho", "tslh_missing"]


def feature_names():
    names = []
    for s in SIGNALS:
        names += [f"{s}_lag{k}" for k in LAGS]
        for w in WINDOWS:
            names += [f"{s}_mean{w}", f"{s}_std{w}"]
        names.append(f"{s}_slope{SLOPE_WIN}")
    names += CONTEXT
    return names


FEATURES_RICH = feature_names()


def _roll_mean_std(vals, j, w):
    win = vals[max(0, j - w + 1):j + 1]
    win = win[~np.isnan(win)]
    if win.size == 0:
        return math.nan, 0.0
    return float(np.mean(win)), float(np.std(win)) if win.size >= 2 else 0.0


def _slope(vals, j, w):
    win = vals[max(0, j - w + 1):j + 1].astype(float)
    mask = ~np.isnan(win)
    if mask.sum() < 2:
        return math.nan
    x = np.arange(len(win))[mask]
    y = win[mask]
    xm = x.mean()
    denom = np.sum((x - xm) ** 2)
    if denom == 0:
        return 0.0
    return float(np.sum((x - xm) * (y - y.mean())) / denom)


def build_rich_vector(trace: dict, j: int) -> dict:
    rsrp = trace["rsrp"]
    nrx = trace["nrx_rsrp"]
    margin = nrx - rsrp                     # within-trace neighbour margin series
    series = {"rsrp": rsrp, "rsrq": trace["rsrq"], "snr": trace["snr"],
              "cqi": trace["cqi"], "nrx_rsrp": nrx, "nrx_margin": margin}

    fv = {}
    for s in SIGNALS:
        arr = series[s]
        for k in LAGS:
            fv[f"{s}_lag{k}"] = float(arr[j - k]) if (j - k) >= 0 and not np.isnan(arr[j - k]) else math.nan
        for w in WINDOWS:
            m, sd = _roll_mean_std(arr, j, w)
            fv[f"{s}_mean{w}"] = m
            fv[f"{s}_std{w}"] = sd
        fv[f"{s}_slope{SLOPE_WIN}"] = _slope(arr, j, SLOPE_WIN)

    # mobility / context (reuse the causal helpers)
    dist = trace.get("serving_distance")
    if dist is not None:
        dj = dist[j]
        fv["serving_distance"] = float(dj) if not np.isnan(dj) else math.nan
        fv["serving_distance_delta"] = F.first_delta(dist, j)
        fv["dist_missing"] = 1.0 if np.isnan(dj) else 0.0
    else:
        fv["serving_distance"] = math.nan
        fv["serving_distance_delta"] = math.nan
        fv["dist_missing"] = 1.0
    fv["speed"] = float(trace["speed"][j])
    fv["network_mode_num"] = float(trace["network_mode_num"][j])
    fv["nrx_missing"] = 1.0 if np.isnan(nrx[j]) else 0.0
    tslh = F.time_since_last_ho(trace["cell_id"], trace["time_sec"], j)
    fv["time_since_last_ho"] = tslh
    fv["tslh_missing"] = 1.0 if math.isnan(tslh) else 0.0
    return fv
