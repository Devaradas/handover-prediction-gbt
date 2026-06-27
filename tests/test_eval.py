"""Tests for the evaluation harness: splits, metrics, CIs, DeLong."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

import metrics
import splits


# --------------------------------------------------------------------------
# Confusion / F1 oracle (sanity check against a known confusion matrix)
# --------------------------------------------------------------------------
def test_confusion_and_f1_matches_paper_arithmetic():
    # TP=104, FN=63, FP=53, TN=281 -> F1 = 0.642
    y_true = np.array(["Pending_Handover"] * 167 + ["No_Handover"] * 334)
    y_pred = np.array(
        ["Pending_Handover"] * 104 + ["No_Handover"] * 63 +     # 167 positives
        ["Pending_Handover"] * 53 + ["No_Handover"] * 281        # 334 negatives
    )
    m = metrics.basic_metrics(y_true, y_pred)
    assert (m["TP"], m["FN"], m["FP"], m["TN"]) == (104, 63, 53, 281)
    assert m["f1"] == pytest.approx(0.642, abs=1e-3)
    assert m["precision"] == pytest.approx(0.662, abs=1e-3)
    assert m["recall"] == pytest.approx(0.623, abs=1e-3)


# --------------------------------------------------------------------------
# DeLong AUC must match sklearn's point estimate
# --------------------------------------------------------------------------
def test_auc_delong_matches_sklearn():
    rng = np.random.default_rng(1)
    y = np.where(rng.random(400) < 0.4, "Pending_Handover", "No_Handover")
    score = rng.random(400) + (y == "Pending_Handover") * 0.5  # informative
    auc, var = metrics.auc_delong(y, score)
    sk = roc_auc_score((y == "Pending_Handover").astype(int), score)
    assert auc == pytest.approx(sk, abs=1e-6)
    assert var > 0


def test_auc_delong_ci_brackets_point():
    rng = np.random.default_rng(2)
    y = np.where(rng.random(300) < 0.5, "Pending_Handover", "No_Handover")
    score = rng.random(300) + (y == "Pending_Handover") * 0.4
    auc, lo, hi = metrics.auc_delong_ci(y, score)
    assert 0.0 <= lo <= auc <= hi <= 1.0


# --------------------------------------------------------------------------
# Bootstrap CI brackets the point estimate
# --------------------------------------------------------------------------
def test_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(3)
    y = np.where(rng.random(500) < 0.4, "Pending_Handover", "No_Handover")
    pred = np.where(rng.random(500) < 0.4, "Pending_Handover", "No_Handover")
    f1 = lambda yt, yp: metrics.basic_metrics(yt, yp)["f1"]
    point, lo, hi = metrics.bootstrap_ci(y, pred, f1, n_boot=200)
    assert lo <= point <= hi


# --------------------------------------------------------------------------
# Paired Wilcoxon
# --------------------------------------------------------------------------
def test_paired_wilcoxon_detects_difference():
    a = [0.60, 0.62, 0.58, 0.64, 0.61, 0.59, 0.63, 0.60]
    b = [x + 0.05 for x in a]   # b consistently better
    _, p = metrics.paired_wilcoxon(a, b)
    assert p < 0.05


def test_paired_wilcoxon_identical_is_nan():
    a = [0.6, 0.6, 0.6]
    _, p = metrics.paired_wilcoxon(a, a)
    assert np.isnan(p)


# --------------------------------------------------------------------------
# Leave-one-group-out splitter
# --------------------------------------------------------------------------
def test_leave_one_group_out_partitions():
    groups = ["a", "a", "b", "b", "c"]
    folds = list(splits.leave_one_group_out(groups))
    assert [g for g, _, _ in folds] == ["a", "b", "c"]
    for g, tr, te in folds:
        assert (tr | te).all()          # cover everything
        assert not (tr & te).any()      # disjoint
        assert te.sum() == groups.count(g)
