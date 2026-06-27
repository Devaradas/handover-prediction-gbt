"""
Dataset-level network KPIs.

Reports HOP, HOPP, the RLF Q_out proxy, and the throughput-drop windows, all
measured from the recorded traces, plus the winner's inference latency. The
model-attributable, system-level outcome is reported separately by replay.py.

Run:  py -3.12 run_kpis.py --datasets 5G LTE            (all KPIs)
      py -3.12 run_kpis.py --datasets 5G LTE --light    (skip latency)
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

import config
import dataio
import labeling
import model as Model

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
QOUT = -120.0      # dBm, RLF out-of-sync threshold (Q_out)
QOUT_SEC = 3       # consecutive seconds below Q_out
NEAR_HO = 5        # +/- s window around a handover
STABLE = 10        # s from any handover to count as stable


def _consecutive_runs_ge(mask, k):
    runs = 0; c = 0
    for v in mask:
        c = c + 1 if v else 0
        if c == k:
            runs += 1
    return runs


def hop_hopp_rlf(dfm, events, ds):
    sub = dfm[dfm.dataset == ds]
    ev = events[events.dataset == ds]
    rows_total = len(sub); raw_ho = int(sub.is_ho.sum())
    print(f"\n[{ds}] HOP / HOPP / RLF (dataset-level)")
    print(f"  HOP  = {raw_ho}/{rows_total} = {raw_ho/rows_total:.4f} "
          f"({raw_ho/rows_total*100:.2f}% per-sample handover rate)")
    valid = len(ev); pp = int(ev.pingpong.sum())
    print(f"  HOPP = {pp}/{valid} = {pp/max(valid,1)*100:.2f}% of valid-window handovers")

    # RLF: sustained Q_out episodes per trace
    episodes = 0; below_rows = 0
    for _, g in sub.groupby("trace_id", sort=False):
        rsrp = g["rsrp"].to_numpy(float)
        m = rsrp <= QOUT
        below_rows += int(np.nansum(m))
        episodes += _consecutive_runs_ge(np.nan_to_num(m, nan=0).astype(bool), QOUT_SEC)
    print(f"  RLF  ~ {episodes} sustained Q_out(<= {QOUT:.0f} dBm, >= {QOUT_SEC}s) episodes; "
          f"rate = {episodes}/{raw_ho} = {episodes/max(raw_ho,1)*100:.1f}% of handovers "
          f"({below_rows} rows below Q_out)")

    # per operator HOP
    op = sub.groupby("operator").apply(
        lambda g: pd.Series(dict(rows=len(g), HOs=int(g.is_ho.sum()),
                                 HOP_pct=round(100*g.is_ho.sum()/len(g), 2))),
        include_groups=False)
    print("  per-operator HOP:\n" + op.to_string())


def data_rate(dfm, events, ds):
    print(f"\n[{ds}] Data-rate impact (dataset-level; DL/UL kbps)")
    sub = dfm[dfm.dataset == ds]
    ppt = {tid: g.loc[g.pingpong, "t_ho"].to_numpy()
           for tid, g in events[events.dataset == ds].groupby("trace_id")} \
        if "t_ho" in events else {}
    stable_dl, near_dl, pp_dl = [], [], []
    stable_ul, near_ul, pp_ul = [], [], []
    for tid, g in sub.groupby("trace_id", sort=False):
        t = g["time_sec"].to_numpy(float)
        dl = g["dl_bitrate"].to_numpy(float); ul = g["ul_bitrate"].to_numpy(float)
        ho_t = g.loc[g.is_ho, "time_sec"].to_numpy()
        if len(ho_t):
            d = np.min(np.abs(t[:, None] - ho_t[None, :]), axis=1)
        else:
            d = np.full(len(t), 1e9)
        stable = d >= STABLE; near = d <= NEAR_HO
        stable_dl += list(dl[stable]); near_dl += list(dl[near])
        stable_ul += list(ul[stable]); near_ul += list(ul[near])
        ppt_t = ppt.get(tid, np.array([]))
        if len(ppt_t):
            dpp = np.min(np.abs(t[:, None] - ppt_t[None, :]), axis=1)
            pp_dl += list(dl[dpp <= NEAR_HO]); pp_ul += list(ul[dpp <= NEAR_HO])

    def mean(x):
        x = np.array(x, float); x = x[np.isfinite(x)]
        return float(np.mean(x)) if len(x) else float("nan")
    sdl, ndl, pdl = mean(stable_dl), mean(near_dl), mean(pp_dl)
    print(f"  DL stable={sdl:.0f}  near-HO={ndl:.0f} ({(sdl-ndl)/sdl*100:+.1f}%)  "
          f"near-PP={pdl:.0f} ({(sdl-pdl)/sdl*100:+.1f}%)")
    print(f"  UL stable={mean(stable_ul):.0f}  near-HO={mean(near_ul):.0f}  near-PP={mean(pp_ul):.0f}")


def latency(ds):
    print(f"\n[{ds}] Inference latency (winner)")
    tbl = pd.read_csv(os.path.join(config.OUTPUT_DIR, f"training_table_{ds}.csv"))
    tbl = tbl[tbl.dataset == ds]
    X, y = Model.prep_xy(tbl, config.FEATURES_PROPOSED)
    from lightgbm import LGBMClassifier
    est = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                         n_jobs=1, random_state=config.SEED, verbose=-1).fit(X, y)
    t0 = time.perf_counter()
    for _ in range(20):
        est.predict(X[:1])
    single = (time.perf_counter() - t0) / 20 * 1e6
    t0 = time.perf_counter(); est.predict(X); batch = (time.perf_counter() - t0) / len(X) * 1e6
    print(f"  single-sample predict: {single:.1f} us   batched: {batch:.2f} us/sample")
    print(f"  feature assembly: {config.RSRP_STD_LOOKBACK} sample window at ~1 Hz "
          f"-> ~{config.RSRP_STD_LOOKBACK} s assembly latency dominates inference "
          "-> Near-RT RIC (10ms-1s) class")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["5G", "LTE"])
    ap.add_argument("--light", action="store_true")
    args = ap.parse_args()
    raw = dataio.load_all(tuple(args.datasets))
    events, dfm = labeling.extract_events(raw)
    for ds in args.datasets:
        print(f"\n################## {ds} KPIs ##################")
        hop_hopp_rlf(dfm, events, ds)
        data_rate(dfm, events, ds)
        if not args.light:
            latency(ds)


if __name__ == "__main__":
    main()
