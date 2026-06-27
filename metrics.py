"""
Classification metrics with statistical rigour:
bootstrap confidence intervals, DeLong AUC variance/CI, and paired Wilcoxon
tests across folds. Positive class is 'Pending_Handover'.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

POS = "Pending_Handover"


# --------------------------------------------------------------------------
# Point metrics from a confusion matrix
# --------------------------------------------------------------------------
def confusion(y_true, y_pred, pos=POS):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    t = (y_true == pos)
    p = (y_pred == pos)
    TP = int(np.sum(t & p))
    FN = int(np.sum(t & ~p))
    FP = int(np.sum(~t & p))
    TN = int(np.sum(~t & ~p))
    return TP, FN, FP, TN


def metrics_from_confusion(TP, FN, FP, TN):
    prec = TP / max(TP + FP, 1)
    rec = TP / max(TP + FN, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    acc = (TP + TN) / max(TP + TN + FP + FN, 1)
    spec = TN / max(TN + FP, 1)
    npv = TN / max(TN + FN, 1)
    return dict(precision=prec, recall=rec, f1=f1, accuracy=acc,
               specificity=spec, npv=npv, TP=TP, FN=FN, FP=FP, TN=TN)


def basic_metrics(y_true, y_pred, pos=POS):
    return metrics_from_confusion(*confusion(y_true, y_pred, pos))


# --------------------------------------------------------------------------
# ROC AUC + DeLong variance / CI
# --------------------------------------------------------------------------
def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def auc_delong(y_true, scores, pos=POS):
    """Return (auc, variance) via the DeLong estimator (single classifier)."""
    label = (np.asarray(y_true) == pos).astype(int)
    s = np.asarray(scores, dtype=float)
    pos_s = s[label == 1]
    neg_s = s[label == 0]
    m, n = len(pos_s), len(neg_s)
    if m == 0 or n == 0:
        return float("nan"), float("nan")
    tx = _compute_midrank(pos_s)
    ty = _compute_midrank(neg_s)
    txy = _compute_midrank(np.concatenate([pos_s, neg_s]))
    auc = (np.sum(txy[:m]) - m * (m + 1) / 2) / (m * n)
    v01 = (txy[:m] - tx) / n
    v10 = 1.0 - (txy[m:] - ty) / m
    s01 = np.var(v01, ddof=1) if m > 1 else 0.0
    s10 = np.var(v10, ddof=1) if n > 1 else 0.0
    var = s01 / m + s10 / n
    return float(auc), float(var)


def auc_delong_ci(y_true, scores, pos=POS, alpha=0.05):
    auc, var = auc_delong(y_true, scores, pos)
    if not np.isfinite(var) or var <= 0:
        return auc, auc, auc
    z = stats.norm.ppf(1 - alpha / 2)
    half = z * np.sqrt(var)
    return auc, max(0.0, auc - half), min(1.0, auc + half)


# --------------------------------------------------------------------------
# Bootstrap CI for any scalar metric
# --------------------------------------------------------------------------
def bootstrap_ci(y_true, y_score_or_pred, metric_fn, n_boot=1000, seed=42, alpha=0.05):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    yv = np.asarray(y_score_or_pred)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(metric_fn(y_true[idx], yv[idx]))
        except Exception:  # noqa: BLE001
            continue
    vals = np.array([v for v in vals if np.isfinite(v)])
    if vals.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = metric_fn(y_true, yv)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


# --------------------------------------------------------------------------
# Paired comparison across folds
# --------------------------------------------------------------------------
def paired_wilcoxon(per_fold_a, per_fold_b):
    """Wilcoxon signed-rank on paired per-fold scores. Returns (statistic, p)."""
    a = np.asarray(per_fold_a, dtype=float)
    b = np.asarray(per_fold_b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 2 or np.all(a == b):
        return float("nan"), float("nan")
    try:
        st, p = stats.wilcoxon(a, b)
        return float(st), float(p)
    except ValueError:
        return float("nan"), float("nan")
