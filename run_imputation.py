"""
Imputation head-to-head comparison. Does a smarter imputation of missing
radio measurements beat the constant sentinel? Five strategies, IDENTICAL LOTO
folds, winning LightGBM on the 17 features (15 imputed value columns + 2 fixed
missingness indicators), both datasets:

  sentinel    constant dead-signal fill (current; parameter-free, cannot leak)
  mean        per-fold train-mean        (SimpleImputer, fit on TRAIN only)
  median      per-fold train-median      (SimpleImputer, fit on TRAIN only)
  model(iter) per-fold IterativeImputer  (BayesianRidge regression = "model-based
                                          estimation", fit on TRAIN only)
  ffill(LOCF) within-trace causal forward-fill of the raw signals, with the
                                          constant sentinel as the fallback for
                                          leading/all-missing gaps (the causal form
                                          of interpolation; see imputation.py). On
                                          5G serving_distance is 100% missing, so
                                          for that column ffill reduces to sentinel
                                          and the 5G ffill contrast is driven by NRx.

The missing-value INDICATOR flags (nrx_missing, dist_missing) are held identical
across all five strategies, so the comparison isolates the effect of the imputed
VALUE, not the presence of the flag. mean / median / model are fit on the
training fold only, never the full data, so every strategy is leakage-safe.

Significance is assessed two ways: pooled bootstrap/DeLong CIs (per strategy) AND
a paired Wilcoxon signed-rank test of each strategy's per-fold F1 against the
sentinel on the identical aligned LOTO folds (the proper paired test; overlapping
marginal CIs alone are only a conservative proxy).

Run:  py -3.12 -u run_imputation.py --datasets 5G LTE
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

import config
import dataio
import imputation as IMP
import labeling
import metrics as M
import splits

pd.set_option("display.width", 200)
POS = "Pending_Handover"
NEG = "No_Handover"
FLAGS = ["dist_missing", "nrx_missing"]
VALCOLS = [c for c in config.FEATURES_PROPOSED if c not in FLAGS]
KEEP = config.FEATURES_PROPOSED + ["label", "trace_id", "dataset", "operator", "motion", "app"]


def winner():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                          class_weight="balanced", n_jobs=-1,
                          random_state=config.SEED, verbose=-1)


def make_imputer(name):
    from sklearn.impute import SimpleImputer
    if name == "mean":
        return SimpleImputer(strategy="mean", keep_empty_features=True)
    if name == "median":
        return SimpleImputer(strategy="median", keep_empty_features=True)
    if name == "model":
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        # max_iter raised from 10 -> 30 so the BayesianRidge imputer is given a fair
        # chance to converge; it still does not beat the sentinel.
        return IterativeImputer(max_iter=30, random_state=config.SEED,
                                keep_empty_features=True)
    return None  # sentinel handled separately


def _fold_xy(tr, te, name):
    if name == "sentinel":
        Xtr_v = IMP.sentinel_fill(tr[VALCOLS], VALCOLS).to_numpy(dtype=float)
        Xte_v = IMP.sentinel_fill(te[VALCOLS], VALCOLS).to_numpy(dtype=float)
    else:
        imp = make_imputer(name)
        Xtr_v = imp.fit_transform(tr[VALCOLS].to_numpy(dtype=float))
        Xte_v = imp.transform(te[VALCOLS].to_numpy(dtype=float))
    Xtr = np.hstack([Xtr_v, tr[FLAGS].to_numpy(dtype=float)])
    Xte = np.hstack([Xte_v, te[FLAGS].to_numpy(dtype=float)])
    return Xtr, Xte


def run_strategy(table, name, label=None):
    yt_all, yp_all, sc_all, per_fold_f1 = [], [], [], []
    for _g, trm, tem in splits.loto(table):
        tr, te = table[trm], table[tem]
        if tr["label"].nunique() < 2:
            continue
        Xtr, Xte = _fold_xy(tr, te, name)
        ytr = tr["label"].to_numpy()
        yte = te["label"].to_numpy()
        est = winner().fit(Xtr, ytr)
        pidx = list(est.classes_).index(POS)
        sc_all.append(est.predict_proba(Xte)[:, pidx])
        ypf = est.predict(Xte)
        yp_all.append(ypf)
        yt_all.append(yte)
        # per-fold F1 on the SAME (identical, aligned) LOTO folds for a paired test
        per_fold_f1.append(M.basic_metrics(yte, ypf)["f1"])
    yt = np.concatenate(yt_all)
    yp = np.concatenate(yp_all)
    sc = np.concatenate(sc_all)
    res = M.basic_metrics(yt, yp)
    auc, lo, hi = M.auc_delong_ci(yt, sc)
    _f1, f1lo, f1hi = M.bootstrap_ci(
        yt, yp, lambda a, b: M.basic_metrics(a, b)["f1"], n_boot=500)
    return dict(strategy=label or name,
                F1=round(res["f1"], 3), F1_CI=f"[{f1lo:.3f},{f1hi:.3f}]",
                AUC=round(auc, 3), AUC_CI=f"[{lo:.3f},{hi:.3f}]",
                Precision=round(res["precision"], 3), Recall=round(res["recall"], 3),
                _per_fold_f1=per_fold_f1)


def _build_table(events, dfm, ds):
    g = events[(~events.pingpong) & (events.dataset == ds)].copy()
    negs = labeling.sample_negatives(dfm[dfm.dataset == ds],
                                     len(g) * config.NEG_POS_RATIO, seed=config.SEED)
    g["label"] = POS
    negs["label"] = NEG
    return pd.concat([g.reindex(columns=KEEP), negs.reindex(columns=KEEP)],
                     ignore_index=True)


def build_tables(raw, datasets):
    events, dfm = labeling.extract_events(raw)
    raw_ff = IMP.forward_fill_traces(raw)
    events_ff, dfm_ff = labeling.extract_events(raw_ff)
    base, ff = {}, {}
    for ds in datasets:
        base[ds] = _build_table(events, dfm, ds)
        t = _build_table(events_ff, dfm_ff, ds)
        # Row-aligned by construction (same events + same negative seed): graft the
        # ORIGINAL missing flags so only the imputed VALUE differs across strategies.
        assert len(t) == len(base[ds]), f"{ds}: ffill/base row count mismatch"
        assert (t["trace_id"].to_numpy() == base[ds]["trace_id"].to_numpy()).all(), \
            f"{ds}: ffill/base row order mismatch"
        t[FLAGS] = base[ds][FLAGS].to_numpy()
        ff[ds] = t
    return base, ff


def _missing_report(tbl):
    rates = {c: float(tbl[c].isna().mean()) for c in
             ("nrx_rsrp", "nrx_rsrq", "nrx_margin", "serving_distance", "rsrp_delta")}
    return "  ".join(f"{c}={r*100:.0f}%" for c, r in rates.items() if r > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["5G", "LTE"])
    args = ap.parse_args()

    print("Loading + building base and forward-filled tables ...")
    raw = dataio.load_all(tuple(args.datasets))
    base, ff = build_tables(raw, args.datasets)

    strategies = ["sentinel", "mean", "median", "model"]
    for ds in args.datasets:
        npos = int((base[ds].label == POS).sum())
        print(f"\n===== {ds} imputation head-to-head "
              f"({len(base[ds])} rows, {npos} pos, {base[ds].trace_id.nunique()} traces) =====")
        print(f"  missing-value rates (value features): {_missing_report(base[ds])}")
        rows = []
        for name in strategies:
            t0 = time.time()
            r = run_strategy(base[ds], name)
            print(f"  {r['strategy']:11s} F1={r['F1']} AUC={r['AUC']} ({time.time()-t0:.0f}s)")
            rows.append(r)
        t0 = time.time()
        r = run_strategy(ff[ds], "sentinel", label="ffill(LOCF)")
        print(f"  {r['strategy']:11s} F1={r['F1']} AUC={r['AUC']} ({time.time()-t0:.0f}s)")
        rows.append(r)

        # Paired significance on the IDENTICAL aligned LOTO folds: overlapping
        # marginal CIs are only a conservative proxy; this is the proper per-fold paired
        # Wilcoxon of each strategy's F1 against the sentinel.
        sent_folds = next(r["_per_fold_f1"] for r in rows if r["strategy"] == "sentinel")
        print(f"  paired Wilcoxon vs sentinel (per-fold F1, n={len(sent_folds)} folds):")
        for r in rows:
            if r["strategy"] == "sentinel":
                r["paired_p_vs_sentinel"], r["mean_foldF1_delta"] = np.nan, 0.0
                continue
            _stat, p = M.paired_wilcoxon(r["_per_fold_f1"], sent_folds)
            mean_d = float(np.mean(np.array(r["_per_fold_f1"]) - np.array(sent_folds)))
            r["paired_p_vs_sentinel"] = round(p, 4) if np.isfinite(p) else np.nan
            r["mean_foldF1_delta"] = round(mean_d, 4)
            tag = "SIG" if (np.isfinite(p) and p < 0.05) else "n.s."
            print(f"    {r['strategy']:11s} mean per-fold dF1={mean_d:+.4f}  "
                  f"p={r['paired_p_vs_sentinel']}  [{tag}]")

        out = pd.DataFrame([{k: v for k, v in r.items() if k != "_per_fold_f1"} for r in rows])
        print(out.to_string(index=False))
        sent = out[out.strategy == "sentinel"].iloc[0]
        best = out.sort_values("F1", ascending=False).iloc[0]
        print(f"  sentinel: F1={sent.F1} AUC={sent.AUC}  |  best: {best.strategy} "
              f"F1={best.F1} (delta {best.F1-sent.F1:+.3f})")
        out.to_csv(os.path.join(config.OUTPUT_DIR, f"results_imputation_{ds}.csv"), index=False)


if __name__ == "__main__":
    main()
