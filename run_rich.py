"""
Best-combination comparison.

Every model in the zoo is evaluated on the SAME rich reduction features, the SAME
LOTO folds, the SAME constant-sentinel preprocessing and 2:1 negatives, at the
SAME pre-registered hyperparameters as the base-17 bake-off (model.model_zoo).
Only the model varies, so the winner is selected on equal footing and no reported
number uses feature-set-specific, hand-tuned hyperparameters. The training-free
3GPP A3+B2 rule is included on the same table for reference.

Also reports the feature-set ablation: the winner on base-17 (results_{ds}.csv)
vs rich-86, at identical hyperparameters (isolates the feature-set effect).

Run:  py -3.12 run_rich.py --datasets 5G LTE
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

import config
import dataio
import features_rich as FR
import labeling
import run_models as RM

pd.set_option("display.width", 200)
POS = "Pending_Handover"


def build_rich_tables(raw, datasets):
    events, dfm = labeling.extract_events(raw, feature_fn=FR.build_rich_vector)
    genuine = events[~events["pingpong"]]
    keep = FR.FEATURES_RICH + ["label", "trace_id", "dataset", "operator", "motion", "app"]
    tables = {}
    for ds in datasets:
        g = genuine[genuine.dataset == ds].copy()
        sub = dfm[dfm.dataset == ds]
        negs = labeling.sample_negatives(sub, len(g) * config.NEG_POS_RATIO,
                                         feature_fn=FR.build_rich_vector)
        g["label"] = POS
        negs["label"] = "No_Handover"
        t = pd.concat([g.reindex(columns=keep), negs.reindex(columns=keep)],
                      ignore_index=True)
        # bare radio aliases (lag-0 == present sample) so the training-free A3+B2
        # rule can be evaluated on the same rich table, for a like-for-like row.
        for bare, lag in (("rsrp", "rsrp_lag0"), ("nrx_rsrp", "nrx_rsrp_lag0"),
                          ("nrx_margin", "nrx_margin_lag0")):
            t[bare] = t[lag]
        tables[ds] = t
    return tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["5G", "LTE"])
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()

    print(f"Building rich tables ({len(FR.FEATURES_RICH)} features: "
          "multi-lag + rolling mean/std + slope per signal) ...")
    raw = dataio.load_all(tuple(args.datasets))
    tables = build_rich_tables(raw, args.datasets)

    for ds in args.datasets:
        tbl = tables[ds]
        npos = int((tbl.label == POS).sum())
        print(f"\n===== {ds} rich, full zoo @ pre-registered hyperparameters "
              f"({len(tbl)} rows, {npos} pos, {tbl.trace_id.nunique()} traces, "
              f"{len(FR.FEATURES_RICH)} feats) =====")
        out = RM.evaluate(tbl, FR.FEATURES_RICH, args.models)
        print(out.to_string(index=False))
        out.to_csv(os.path.join(config.OUTPUT_DIR, f"results_rich_{ds}.csv"), index=False)

        # feature-set ablation: rich winner vs base-17 winner (same hyperparameters)
        bp = os.path.join(config.OUTPUT_DIR, f"results_{ds}.csv")
        if os.path.exists(bp):
            bdf = pd.read_csv(bp)
            bw = bdf[bdf.model.str.contains("WINNER")]
            rw = out[out.model.str.contains("WINNER")]
            if len(bw) and len(rw):
                bF, bA = float(bw.iloc[0].F1), float(bw.iloc[0].AUC)
                rF, rA = float(rw.iloc[0].F1), float(rw.iloc[0].AUC)
                print(f"  feature ablation: base-17 winner F1={bF:.3f} AUC={bA:.3f}  ->  "
                      f"rich-86 winner F1={rF:.3f} AUC={rA:.3f}  "
                      f"(delta F1 {rF-bF:+.3f}, AUC {rA-bA:+.3f})")


if __name__ == "__main__":
    main()
