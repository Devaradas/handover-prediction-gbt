"""
Model zoo + leakage-safe cross-validation runner.

Strong learned baselines (Logistic Regression, Gaussian NB, calibrated linear
SVM, Random Forest, HistGBM, LightGBM, XGBoost) are run under the SAME folds as
the interpretable proposed CART, providing a broad baseline family. A faithful, inter-RAT-aware 3GPP A3+B2 rule is included because A3
alone (intra-RAT RSRP comparison) cannot trigger 5G<->LTE handovers.

Preprocessing is constant-sentinel imputation (config.SENTINEL); scalers, when
used, are fit inside a per-fold Pipeline so no test statistic leaks.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

import config
import metrics as M

warnings.filterwarnings("ignore")

POS = "Pending_Handover"
NEG = "No_Handover"


# --------------------------------------------------------------------------
# Feature matrix assembly (constant-sentinel imputation = leakage-safe)
# --------------------------------------------------------------------------
def prep_xy(df, feature_set):
    X = df[feature_set].copy()
    for col in feature_set:
        X[col] = X[col].fillna(config.SENTINEL.get(col, config.SENTINEL_DEFAULT))
    return X.to_numpy(dtype=float), df["label"].to_numpy()


# --------------------------------------------------------------------------
# Model zoo: name -> factory (fresh estimator per fold)
# --------------------------------------------------------------------------
def model_zoo():
    seed = config.SEED

    def proposed_dt():
        return DecisionTreeClassifier(
            criterion="gini", min_samples_leaf=config.DT_MIN_LEAF,
            max_leaf_nodes=config.DT_MAX_LEAF_NODES, class_weight="balanced",
            random_state=seed)

    def logreg():
        return Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000,
                                                    class_weight="balanced"))])

    def gnb():
        return GaussianNB()

    def linsvm():
        base = Pipeline([("sc", StandardScaler()),
                         ("clf", LinearSVC(class_weight="balanced"))])
        return CalibratedClassifierCV(base, method="sigmoid", cv=3)

    def rf():
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                      class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=seed)

    def histgbm():
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                              random_state=seed)

    zoo = {
        "ProposedDT": proposed_dt,
        "LogReg": logreg,
        "GaussianNB": gnb,
        "LinearSVM": linsvm,
        "RandomForest": rf,
        "HistGBM": histgbm,
    }
    try:
        from lightgbm import LGBMClassifier
        zoo["LightGBM"] = lambda: LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            class_weight="balanced", n_jobs=-1, random_state=seed, verbose=-1)
    except Exception:  # noqa: BLE001
        pass
    try:
        from xgboost import XGBClassifier
        zoo["XGBoost"] = lambda: XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=4,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            tree_method="hist", n_jobs=-1, random_state=seed)
    except Exception:  # noqa: BLE001
        pass
    return zoo


def _proba_pos(est, X):
    if hasattr(est, "predict_proba"):
        classes = list(est.classes_)
        return est.predict_proba(X)[:, classes.index(POS)]
    d = est.decision_function(X)
    return (d - d.min()) / (d.ptp() + 1e-12)


def _encode(y):
    # XGBoost needs numeric labels; map POS->1, NEG->0 and back
    return (np.asarray(y) == POS).astype(int)


# --------------------------------------------------------------------------
# Cross-validation runner (accumulates out-of-fold predictions)
# --------------------------------------------------------------------------
def run_cv(df, feature_set, factory, split_iter, label="model", needs_int=False,
           meta_cols=None):
    yt_all, yp_all, sc_all = [], [], []
    meta_all = []
    per_fold_f1, n_folds, n_skip = [], 0, 0

    for g, tr_mask, te_mask in split_iter(df):
        tr, te = df[tr_mask], df[te_mask]
        if tr["label"].nunique() < 2:
            n_skip += 1
            continue
        Xtr, ytr = prep_xy(tr, feature_set)
        Xte, yte = prep_xy(te, feature_set)
        est = factory()
        if needs_int:
            est.fit(Xtr, _encode(ytr))
            sc = est.predict_proba(Xte)[:, 1] if hasattr(est, "predict_proba") \
                else est.predict(Xte)
            yp = np.where(est.predict(Xte) == 1, POS, NEG)
        else:
            est.fit(Xtr, ytr)
            sc = _proba_pos(est, Xte)
            yp = est.predict(Xte)
        yt_all.append(yte); yp_all.append(yp); sc_all.append(sc)
        if meta_cols:
            meta_all.append(te[meta_cols].reset_index(drop=True))
        if te["label"].nunique() == 2:
            per_fold_f1.append(M.basic_metrics(yte, yp)["f1"])
        n_folds += 1

    yt = np.concatenate(yt_all); yp = np.concatenate(yp_all); sc = np.concatenate(sc_all)
    res = M.basic_metrics(yt, yp)
    auc, lo, hi = M.auc_delong_ci(yt, sc)
    f1p, f1lo, f1hi = M.bootstrap_ci(
        yt, yp, lambda a, b: M.basic_metrics(a, b)["f1"], n_boot=500)
    res.update(dict(model=label, auc=auc, auc_lo=lo, auc_hi=hi,
                    f1_lo=f1lo, f1_hi=f1hi, n_folds=n_folds, n_skip=n_skip,
                    per_fold_f1=per_fold_f1))
    res["_scores"] = sc
    res["_y"] = yt
    res["_pred"] = yp
    if meta_cols:
        import pandas as _pd
        res["_meta"] = _pd.concat(meta_all, ignore_index=True)
    return res


# --------------------------------------------------------------------------
# Faithful 3GPP event rule baseline: A3 (intra-RAT) OR B2 (inter-RAT)
# --------------------------------------------------------------------------
def a3_b2_rule(df, hom=3.0, hyst=2.0, b2_serving_thr=-110.0, b2_nbr_thr=-115.0):
    """
    A3 : neighbour exceeds serving by >= HOM + hysteresis (intra-RAT trigger).
    B2 : serving below threshold AND neighbour above threshold (inter-RAT trigger).
    The NRx block is the pre-switch neighbour visibility that lets the UE see a
    (possibly different-RAT) target before the cell change.
    Returns (y_pred, score) aligned to df rows.
    """
    rsrp = df["rsrp"].to_numpy(dtype=float)
    nbr = df["nrx_rsrp"].to_numpy(dtype=float)
    margin = df["nrx_margin"].to_numpy(dtype=float)
    a3 = np.where(np.isnan(margin), False, margin >= (hom + hyst))
    b2 = (~np.isnan(nbr)) & (rsrp <= b2_serving_thr) & (nbr >= b2_nbr_thr)
    fire = a3 | b2
    # a soft score for ROC: neighbour margin, with B2 boosted
    score = np.where(np.isnan(margin), -50.0, margin)
    score = np.where(b2, np.maximum(score, 0.0) + 5.0, score)
    yp = np.where(fire, POS, NEG)
    return yp, score
