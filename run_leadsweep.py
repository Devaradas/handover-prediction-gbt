"""
Lead-time optimisation: how far ahead should we predict?

For each candidate lead L (seconds), re-extract the pre-handover snapshot at ~L s
before each handover (window [L-1, L+1]), rebuild the training table, and evaluate
the winning model (LightGBM) under leave-one-trace-out, per dataset. This turns the
inherited "2 s" default into an evidence-based choice: accuracy vs lead time.

Run:  py -3.12 run_leadsweep.py --leads 1 2 3 4 5
"""
from __future__ import annotations

import argparse
import os
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

import config
import dataio
import labeling
import metrics as M
import model as Model
import splits

pd.set_option("display.width", 160)


def cfg_for_lead(L, span=1.0):
    c = SimpleNamespace(**{k: getattr(config, k) for k in dir(config) if k.isupper()})
    c.PREDICT_WIN_LO = max(0.5, L - span)
    c.PREDICT_WIN_HI = L + span
    c.PREDICT_TARGET = L
    return c


def winner():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                          class_weight="balanced", n_jobs=-1,
                          random_state=config.SEED, verbose=-1)


def build_table(genuine, dfm, ds, cfg):
    g = genuine[genuine.dataset == ds].copy()
    sub = dfm[dfm.dataset == ds]
    negs = labeling.sample_negatives(sub, len(g) * config.NEG_POS_RATIO, cfg)
    keep = config.FEATURES_PROPOSED + ["label", "trace_id", "dataset",
                                       "operator", "motion", "app"]
    g["label"] = "Pending_Handover"; negs["label"] = "No_Handover"
    return pd.concat([g.reindex(columns=keep), negs.reindex(columns=keep)],
                     ignore_index=True), len(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", nargs="+", type=float, default=[1, 2, 3, 4, 5])
    ap.add_argument("--datasets", nargs="+", default=["5G", "LTE"])
    args = ap.parse_args()

    print("Loading raw traces once ...")
    raw = dataio.load_all(tuple(args.datasets))

    rows = []
    for L in args.leads:
        t0 = time.time()
        cfg = cfg_for_lead(L)
        events, dfm = labeling.extract_events(raw, cfg)
        genuine = events[~events["pingpong"]]
        for ds in args.datasets:
            tbl, npos = build_table(genuine, dfm, ds, cfg)
            res = Model.run_cv(tbl, config.FEATURES_PROPOSED, winner, splits.loto, "winner")
            rows.append(dict(lead_s=L, dataset=ds, valid_pos=npos,
                             F1=round(res["f1"], 3),
                             F1_CI=f"[{res['f1_lo']:.3f},{res['f1_hi']:.3f}]",
                             AUC=round(res["auc"], 3),
                             AUC_CI=f"[{res['auc_lo']:.3f},{res['auc_hi']:.3f}]",
                             Precision=round(res["precision"], 3),
                             Recall=round(res["recall"], 3)))
            print(f"  lead={L}s {ds}: pos={npos} F1={res['f1']:.3f} AUC={res['auc']:.3f}")
        print(f"  [lead {L}s done in {time.time()-t0:.0f}s]")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(config.OUTPUT_DIR, "leadtime_sweep.csv"), index=False)
    print("\n=== Lead-time sweep (winner = LightGBM, LOTO) ===")
    for ds in args.datasets:
        d = out[out.dataset == ds]
        print(f"\n[{ds}]")
        print(d[["lead_s", "valid_pos", "F1", "F1_CI", "AUC", "AUC_CI",
                 "Precision", "Recall"]].to_string(index=False))
        best = d.loc[d["F1"].idxmax()]
        print(f"  accuracy-optimal lead = {best['lead_s']}s (F1={best['F1']}, AUC={best['AUC']})")
    print("\n-> outputs/leadtime_sweep.csv")


if __name__ == "__main__":
    main()
