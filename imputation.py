"""
Imputation strategies for the missing-radio-measurement head-to-head (constant-sentinel imputation versus interpolation, mean imputation, and
model-based estimation).

Two families:
  - matrix-level fills applied to the assembled feature table inside each LOTO
    fold (constant sentinel, train-fitted mean/median, model-based iterative);
    handled in run_imputation.py.
  - signal-level CAUSAL forward-fill (LOCF) implemented here: it carries the
    last OBSERVED sample forward and never reads a future sample. This is the
    only temporally-aware imputer admissible in a proactive predictor; two-sided
    linear interpolation would borrow a future measurement to fill a gap and is
    therefore inadmissible (it would break the causal guarantee the whole
    pipeline rests on).
"""
from __future__ import annotations

import numpy as np

import config

# Raw signals that are forward-filled within each trace before feature assembly.
FFILL_COLS = ["rsrp", "rsrq", "snr", "cqi", "rssi", "speed",
              "nrx_rsrp", "nrx_rsrq", "serving_distance"]


def causal_ffill(arr) -> np.ndarray:
    """
    Last-observation-carried-forward over a 1-D array.

    out[i] depends only on arr[:i+1] (causal). Leading NaNs that have no prior
    observation stay NaN.
    """
    arr = np.asarray(arr, dtype=float)
    out = arr.copy()
    last = np.nan
    for i in range(len(out)):
        if not np.isnan(out[i]):
            last = out[i]
        elif not np.isnan(last):
            out[i] = last
    return out


def forward_fill_traces(df, cols=FFILL_COLS):
    """Within-trace causal forward-fill of `cols`. Never crosses a trace boundary."""
    df = df.copy()
    for _tid, idx in df.groupby("trace_id", sort=False).groups.items():
        idx = list(idx)
        for c in cols:
            if c in df.columns:
                df.loc[idx, c] = causal_ffill(df.loc[idx, c].to_numpy(dtype=float))
    return df


def sentinel_fill(X, cols):
    """Constant dead-signal fill (the current default) for value columns."""
    X = X.copy()
    for c in cols:
        X[c] = X[c].fillna(config.SENTINEL.get(c, config.SENTINEL_DEFAULT))
    return X
