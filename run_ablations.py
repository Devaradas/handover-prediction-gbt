"""
Ablations and sensitivities on the winning model (LightGBM).

Covers:
  NRx-block lift with paired Wilcoxon          missingness -> near-HO leakage check
  permutation importance and zero-Gini check   per-motion plus LOMO and LOOO transfer
  ping-pong tau sensitivity                    neg:pos ratio sensitivity

Run:  py -3.12 run_ablations.py --datasets 5G LTE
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
import metrics as M
import model as Model
import splits

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
POS = "Pending_Handover"


def winner():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                          class_weight="balanced", n_jobs=-1,
                          random_state=config.SEED, verbose=-1)


def _summ(res):
    return (f"F1={res['f1']:.3f} [{res['f1_lo']:.3f},{res['f1_hi']:.3f}]  "
            f"AUC={res['auc']:.3f} [{res['auc_lo']:.3f},{res['auc_hi']:.3f}]  "
            f"P={res['precision']:.3f} R={res['recall']:.3f}")


def nrx_ablation(df, ds):
    print(f"\n[{ds}] NRx-block ablation (does the neighbour block help the winner?)")
    serv = Model.run_cv(df, config.FEATURES_SERVING, winner, splits.loto, "serving")
    prop = Model.run_cv(df, config.FEATURES_PROPOSED, winner, splits.loto, "proposed")
    _, p = M.paired_wilcoxon(prop["per_fold_f1"], serv["per_fold_f1"])
    print(f"  serving-only : {_summ(serv)}")
    print(f"  + NRx block  : {_summ(prop)}")
    print(f"  delta F1 = {prop['f1']-serv['f1']:+.3f}  AUC {prop['auc']-serv['auc']:+.3f}"
          f"  (paired Wilcoxon p={p:.4f})")
    return prop


def missingness_ablation(df, ds):
    print(f"\n[{ds}] Missingness-indicator ablation ('missing = near-HO' leakage check)")
    no_ind = [c for c in config.FEATURES_PROPOSED if c not in ("dist_missing", "nrx_missing")]
    full = Model.run_cv(df, config.FEATURES_PROPOSED, winner, splits.loto, "with-ind")
    drop = Model.run_cv(df, no_ind, winner, splits.loto, "no-ind")
    print(f"  with missing indicators : {_summ(full)}")
    print(f"  without indicators      : {_summ(drop)}")
    print(f"  delta F1 from indicators = {full['f1']-drop['f1']:+.3f} "
          "(large positive would imply leakage via missingness)")


def per_motion(df, ds):
    print(f"\n[{ds}] Per-motion-mode performance (winner, LOTO out-of-fold)")
    res = Model.run_cv(df, config.FEATURES_PROPOSED, winner, splits.loto, "winner",
                       meta_cols=["motion"])
    meta = res["_meta"]; y = res["_y"]; yp = res["_pred"]; sc = res["_scores"]
    rows = []
    for mot, gi in meta.groupby("motion").groups.items():
        gi = np.asarray(list(gi))
        yy, pp, ss = y[gi], yp[gi], sc[gi]
        mm = M.basic_metrics(yy, pp)
        auc = M.auc_delong(yy, ss)[0] if len(set(yy)) == 2 else float("nan")
        rows.append(dict(motion=mot, n=len(gi), pos=int((yy == POS).sum()),
                         F1=round(mm["f1"], 3), Precision=round(mm["precision"], 3),
                         Recall=round(mm["recall"], 3),
                         Specificity=round(mm["specificity"], 3),
                         AUC=round(auc, 3) if np.isfinite(auc) else np.nan))
    print(pd.DataFrame(rows).to_string(index=False))


def transfer(df, ds, splitter, name):
    print(f"\n[{ds}] {name} transfer (winner)")
    res = Model.run_cv(df, config.FEATURES_PROPOSED, winner, splitter, "winner",
                       meta_cols=["motion", "operator"])
    print(f"  pooled out-of-fold: {_summ(res)}  ({res['n_folds']} folds, "
          f"{res['n_skip']} single-class-train skipped)")


def permutation_importance(df, ds):
    print(f"\n[{ds}] Permutation importance (winner, held-out 30% traces)")
    from sklearn.inspection import permutation_importance as pi
    traces = df.trace_id.unique().copy()
    np.random.default_rng(config.SEED).shuffle(traces)
    cut = int(0.7 * len(traces)); tr_set = set(traces[:cut])
    tr = df[df.trace_id.isin(tr_set)]; te = df[~df.trace_id.isin(tr_set)]
    Xtr, ytr = Model.prep_xy(tr, config.FEATURES_PROPOSED)
    Xte, yte = Model.prep_xy(te, config.FEATURES_PROPOSED)
    est = winner().fit(Xtr, ytr)
    r = pi(est, Xte, yte, n_repeats=8, random_state=config.SEED, scoring="f1_macro", n_jobs=-1)
    imp = sorted(zip(config.FEATURES_PROPOSED, r.importances_mean), key=lambda t: -t[1])
    for f, v in imp:
        flag = "  <- near-zero" if abs(v) < 1e-3 else ""
        print(f"    {f:26s} {v:+.4f}{flag}")


def tau_sweep(ds):
    print(f"\n[{ds}] Ping-pong tau sensitivity (recomputed from event metadata)")
    ev = pd.read_csv(os.path.join(config.OUTPUT_DIR, "events.csv"))
    ev = ev[ev.dataset == ds]
    rows = []
    for tau in [1, 2, 3, 5, 7]:
        n_pp = 0
        for _, r in ev.iterrows():
            meta = dict(returns_to_prev_cell=int(r.returns_to_prev_cell),
                        is_inter_rat=(None if pd.isna(r.is_inter_rat) else int(r.is_inter_rat)),
                        dwell_time=float(r.dwell_time),
                        num_ho_in_window=int(r.num_ho_in_window),
                        num_unique_cells_in_window=int(r.num_unique_cells_in_window))
            if labeling.is_pingpong(meta, tau, max(1, tau - 2),
                                    config.PINGPONG_OSC_K, config.PINGPONG_OSC_CELLS):
                n_pp += 1
        rows.append(dict(tau_intra=tau, tau_inter=max(1, tau - 2), n_events=len(ev),
                         pingpong=n_pp, pingpong_pct=round(100 * n_pp / max(len(ev), 1), 1),
                         genuine=len(ev) - n_pp))
    print(pd.DataFrame(rows).to_string(index=False))


def ratio_sweep(dfm, genuine, ds):
    print(f"\n[{ds}] Negative:positive ratio sensitivity (winner)")
    ev = genuine[genuine.dataset == ds]
    sub = dfm[dfm.dataset == ds]
    keep = config.FEATURES_PROPOSED + ["label", "trace_id", "dataset", "operator", "motion", "app"]
    rows = []
    for ratio in [1, 2, 3, 5]:
        negs = labeling.sample_negatives(sub, len(ev) * ratio, seed=config.SEED)
        pos = ev.copy(); pos["label"] = "Pending_Handover"; negs["label"] = "No_Handover"
        tbl = pd.concat([pos.reindex(columns=keep), negs.reindex(columns=keep)], ignore_index=True)
        res = Model.run_cv(tbl, config.FEATURES_PROPOSED, winner, splits.loto, f"r{ratio}")
        rows.append(dict(ratio=f"{ratio}:1", F1=round(res["f1"], 3), AUC=round(res["auc"], 3),
                         Precision=round(res["precision"], 3), Recall=round(res["recall"], 3)))
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["5G", "LTE"])
    ap.add_argument("--skip-ratio", action="store_true")
    args = ap.parse_args()

    dfm = genuine = None
    if not args.skip_ratio:
        print("Re-extracting events for ratio sweep ...")
        raw = dataio.load_all(tuple(args.datasets))
        events, dfm = labeling.extract_events(raw)
        genuine = events[~events["pingpong"]].copy()

    for ds in args.datasets:
        t0 = time.time()
        tbl = pd.read_csv(os.path.join(config.OUTPUT_DIR, f"training_table_{ds}.csv"))
        tbl = tbl[tbl.dataset == ds]
        print(f"\n################## {ds}  ({len(tbl)} rows, "
              f"{int((tbl.label==POS).sum())} pos) ##################")
        nrx_ablation(tbl, ds)
        missingness_ablation(tbl, ds)
        per_motion(tbl, ds)
        transfer(tbl, ds, splits.lomo, "Leave-One-Motion-Out")
        if tbl.operator.nunique() > 1:
            transfer(tbl, ds, splits.looo, "Leave-One-Operator-Out")
        permutation_importance(tbl, ds)
        tau_sweep(ds)
        if dfm is not None:
            ratio_sweep(dfm, genuine, ds)
        print(f"  [{ds} ablations done in {time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
