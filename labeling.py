"""
Handover event extraction, ping-pong labelling, and negative sampling.

A handover is ANY serving-cell-id change (intra + inter-RAT). Feature vectors
are causal (features.py); ping-pong labels are intentionally post-hoc (they look
a few seconds ahead to decide whether a change was an oscillation). That
anti-causal label construction is a known, disclosed limitation, kept out of the
feature path so it never leaks into inference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
import dataio
import features as F


# --------------------------------------------------------------------------
# Pure, unit-tested primitives
# --------------------------------------------------------------------------
def detect_ho_rows(cell_id: np.ndarray) -> list:
    """Local indices i where cell_id changes between i-1 and i (both non-NaN)."""
    out = []
    for i in range(1, len(cell_id)):
        a, b = cell_id[i], cell_id[i - 1]
        if not np.isnan(a) and not np.isnan(b) and a != b:
            out.append(i)
    return out


def find_prewindow_index(time_sec, i, win_lo=1, win_hi=3, target=2):
    """Index j in [i-30, i-1] with (t_i - t_j) in [win_lo, win_hi], closest to target."""
    best_j, best_diff = None, np.inf
    for j in range(i - 1, max(-1, i - 31), -1):
        dt = time_sec[i] - time_sec[j]
        if dt > win_hi:
            break
        if win_lo <= dt <= win_hi and abs(dt - target) < best_diff:
            best_diff, best_j = abs(dt - target), j
    return best_j


def is_pingpong(meta: dict, tau_intra, tau_inter, osc_k, osc_cells) -> bool:
    """TR 36.839-inspired: dwell/return rule (RAT-dependent tau) OR oscillation rule."""
    pp = False
    if meta.get("returns_to_prev_cell") == 1:
        dwell = meta.get("dwell_time")
        inter = meta.get("is_inter_rat")
        if dwell is not None and not (isinstance(dwell, float) and np.isnan(dwell)):
            if inter == 1 and dwell < tau_inter:
                pp = True
            elif (inter == 0 or inter is None or (isinstance(inter, float) and np.isnan(inter))) \
                    and dwell < tau_intra:
                pp = True
    if meta.get("num_ho_in_window", 0) >= osc_k and \
            meta.get("num_unique_cells_in_window", 99) <= osc_cells:
        pp = True
    return pp


# --------------------------------------------------------------------------
# Trace-level event extraction
# --------------------------------------------------------------------------
def _event_metadata(arr, rat, cell, time, i):
    """Post-HO context used only for ping-pong labelling (looks ahead by design)."""
    n = len(cell)
    rat_from = rat[i - 1]
    rat_to = rat[i]
    is_inter = None
    if rat_from is not None and rat_to is not None:
        is_inter = int(rat_from != rat_to)

    dwell, next_c = np.nan, np.nan
    for k in range(i + 1, n):
        if not np.isnan(cell[k]) and cell[k] != cell[i]:
            dwell = time[k] - time[i]
            next_c = cell[k]
            break
    if np.isnan(dwell):
        dwell = time[n - 1] - time[i]
    returns = int((not np.isnan(next_c)) and next_c == cell[i - 1])

    hc, uc = 0, []
    for k in range(1, n):
        if abs(time[k] - time[i]) <= config.PINGPONG_OSC_WIN:
            if not np.isnan(cell[k]) and not np.isnan(cell[k - 1]) and cell[k] != cell[k - 1]:
                hc += 1
            if not np.isnan(cell[k]):
                uc.append(cell[k])
    return dict(is_inter_rat=is_inter, rat_from=rat_from, rat_to=rat_to,
                dwell_time=float(dwell), returns_to_prev_cell=returns,
                num_ho_in_window=hc, num_unique_cells_in_window=len(set(uc)))


def extract_events(df: pd.DataFrame, cfg=config, feature_fn=None):
    """
    Returns (events_df, df_marked).

    events_df : one row per valid-window handover, with causal features, motion/
                operator/RAT metadata, and a ping-pong flag.
    df_marked : the input frame with added per-row columns 'is_ho' and
                'neg_eligible' (>= NEG_GUARD_SEC from every HO in its trace).
    """
    if feature_fn is None:
        def feature_fn(arr, j):
            return F.build_feature_vector(arr, j, cfg.RSRP_STD_LOOKBACK)

    ev_rows = []
    df = df.copy()
    df["is_ho"] = False
    df["neg_eligible"] = False

    for tid, idx in df.groupby("trace_id", sort=False).groups.items():
        idx = list(idx)
        trace = df.loc[idx]
        arr = dataio.trace_arrays(trace)
        cell, time = arr["cell_id"], arr["time_sec"]
        rat = trace["rat_tier"].to_numpy(dtype=object)
        if len(idx) < 10:
            continue

        ho_local = detect_ho_rows(cell)
        ho_times = [time[i] for i in ho_local]
        for i in ho_local:
            df.at[idx[i], "is_ho"] = True

        # negative eligibility: >= guard seconds from every HO in the trace
        if ho_times:
            ht = np.array(ho_times)
            for li, gi in enumerate(idx):
                if np.min(np.abs(time[li] - ht)) >= cfg.NEG_GUARD_SEC:
                    df.at[gi, "neg_eligible"] = True
        else:
            for gi in idx:
                df.at[gi, "neg_eligible"] = True

        meta0 = trace.iloc[0]
        for i in ho_local:
            j = find_prewindow_index(time, i, cfg.PREDICT_WIN_LO, cfg.PREDICT_WIN_HI,
                                     cfg.PREDICT_TARGET)
            if j is None:
                continue
            fv = feature_fn(arr, j)
            m = _event_metadata(arr, rat, cell, time, i)
            pp = is_pingpong(m, cfg.PINGPONG_TAU_INTRA, cfg.PINGPONG_TAU_INTER,
                             cfg.PINGPONG_OSC_K, cfg.PINGPONG_OSC_CELLS)
            rec = dict(fv)
            rec.update(m)
            rec.update(dict(trace_id=tid, dataset=meta0["dataset"],
                            operator=meta0["operator"], motion=meta0["motion"],
                            app=meta0["app"], t_ho=float(time[i]),
                            pingpong=bool(pp)))
            ev_rows.append(rec)

    events_df = pd.DataFrame(ev_rows)
    return events_df, df


def sample_negatives(df_marked: pd.DataFrame, n_target: int, cfg=config, seed=None,
                     feature_fn=None):
    """Build causal feature rows for `n_target` stable (non-HO) samples."""
    if feature_fn is None:
        def feature_fn(arr, j):
            return F.build_feature_vector(arr, j, cfg.RSRP_STD_LOOKBACK)
    rng = np.random.default_rng(cfg.SEED if seed is None else seed)
    cand = df_marked.index[df_marked["neg_eligible"].to_numpy()].to_numpy()
    rng.shuffle(cand)

    # group negative candidates by trace for within-trace causal feature building
    by_trace = {}
    for tid, idx in df_marked.groupby("trace_id", sort=False).groups.items():
        by_trace[tid] = {gi: li for li, gi in enumerate(list(idx))}
    arr_cache = {}

    rows = []
    for gi in cand:
        if len(rows) >= n_target:
            break
        tid = df_marked.at[gi, "trace_id"]
        local_map = by_trace.get(tid)
        if local_map is None or gi not in local_map:
            continue
        j = local_map[gi]
        if j < 1:
            continue
        if tid not in arr_cache:
            arr_cache[tid] = dataio.trace_arrays(df_marked.loc[list(local_map.keys())])
        fv = feature_fn(arr_cache[tid], j)
        rec = dict(fv)
        rec.update(dict(trace_id=tid, dataset=df_marked.at[gi, "dataset"],
                        operator=df_marked.at[gi, "operator"],
                        motion=df_marked.at[gi, "motion"],
                        app=df_marked.at[gi, "app"], pingpong=False))
        rows.append(rec)
    return pd.DataFrame(rows)
