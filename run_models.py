"""
Model bake-off driver: evaluate the proposed CART, the strong learned baselines, and
the inter-RAT-aware 3GPP A3+B2 rule under leave-one-trace-out, per dataset.

Reports F1 and AUC with confidence intervals, plus a paired Wilcoxon p-value of
each model's per-fold F1 against the proposed CART.

Run:  py -3.12 run_models.py --datasets 5G LTE
      py -3.12 run_models.py --datasets LTE --motions bus --models ProposedDT RandomForest
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

import config
import metrics as M
import model as Model
import splits

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def evaluate(df, feature_set, models=None):
    zoo = Model.model_zoo()
    if models:
        zoo = {k: v for k, v in zoo.items() if k in models}

    # learned models under LOTO
    results = {}
    for name, factory in zoo.items():
        t0 = time.time()
        res = Model.run_cv(df, feature_set, factory, splits.loto, label=name,
                           needs_int=(name == "XGBoost"))
        res["secs"] = time.time() - t0
        results[name] = res
        print(f"  {name:13s} F1={res['f1']:.3f} AUC={res['auc']:.3f} "
              f"({res['secs']:.0f}s, {res['n_folds']} folds)")

    # crown the winner (highest F1 among learned models; AUC breaks ties)
    winner = max(results, key=lambda k: (results[k]["f1"], results[k]["auc"]))
    win_folds = results[winner]["per_fold_f1"]

    rows = []
    for name, res in results.items():
        w_p = np.nan
        if name != winner:
            _, w_p = M.paired_wilcoxon(res["per_fold_f1"], win_folds)
        rows.append(dict(
            model=name + (" (WINNER)" if name == winner else ""),
            F1=round(res["f1"], 3), F1_CI=f"[{res['f1_lo']:.3f},{res['f1_hi']:.3f}]",
            AUC=round(res["auc"], 3), AUC_CI=f"[{res['auc_lo']:.3f},{res['auc_hi']:.3f}]",
            Precision=round(res["precision"], 3), Recall=round(res["recall"], 3),
            Specificity=round(res["specificity"], 3),
            wilcoxon_p_vs_winner=round(w_p, 4) if np.isfinite(w_p) else np.nan,
            folds=res["n_folds"]))

    # inter-RAT-aware rule baseline (no training)
    yp, sc = Model.a3_b2_rule(df)
    rm = M.basic_metrics(df["label"].to_numpy(), yp)
    auc, lo, hi = M.auc_delong_ci(df["label"].to_numpy(), sc)
    rows.append(dict(model="A3+B2_rule", F1=round(rm["f1"], 3), F1_CI="-",
                     AUC=round(auc, 3), AUC_CI=f"[{lo:.3f},{hi:.3f}]",
                     Precision=round(rm["precision"], 3), Recall=round(rm["recall"], 3),
                     Specificity=round(rm["specificity"], 3),
                     wilcoxon_p_vs_winner=np.nan, folds="-"))
    print(f"  WINNER: {winner}  (F1={results[winner]['f1']:.3f}, "
          f"AUC={results[winner]['auc']:.3f})")
    return pd.DataFrame(rows).sort_values("F1", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["5G", "LTE"])
    ap.add_argument("--motions", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--table", default=os.path.join(config.OUTPUT_DIR, "training_table.csv"))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    feats = config.FEATURES_PROPOSED
    for ds in args.datasets:
        # prefer the per-dataset 2:1 table; fall back to the pooled table
        ds_path = os.path.join(config.OUTPUT_DIR, f"training_table_{ds}.csv")
        sub = pd.read_csv(ds_path) if os.path.exists(ds_path) \
            else pd.read_csv(args.table)
        sub = sub[sub.dataset == ds]
        if args.motions:
            sub = sub[sub.motion.isin(args.motions)]
        if len(sub) == 0:
            print(f"[{ds}] no rows, skipping")
            continue
        npos = int((sub.label == "Pending_Handover").sum())
        print(f"\n===== {ds} {'/'.join(args.motions) if args.motions else 'all-motions'}"
              f"  ({len(sub)} rows, {npos} pos, {sub.trace_id.nunique()} traces) =====")
        tbl = evaluate(sub, feats, args.models)
        print(tbl.to_string(index=False))
        out = os.path.join(config.OUTPUT_DIR,
                           f"results_{ds}{('_'+args.tag) if args.tag else ''}.csv")
        tbl.to_csv(out, index=False)
        print(f"  -> {out}")


if __name__ == "__main__":
    main()
