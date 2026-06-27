"""
Central configuration for the multi-RAT proactive-handover pipeline.

Two real drive-test datasets (Raca et al. 2018 LTE, Raca et al. 2020 5G),
organised by mode of motion. Every magic number lives here so the experiments
are auditable and the sensitivity sweeps (tau, neg:pos ratio,
hyperparameters) have a single source of truth.
"""
from __future__ import annotations

import os

# --------------------------------------------------------------------------
# Dataset roots (absolute; resolved on this machine)
# --------------------------------------------------------------------------
_EXP = r"C:\Users\iamaj\OneDrive\Desktop\Graduation_Project - Expirementing"
DATA_ROOT = os.path.join(_EXP, "Data")

G5_ROOT = os.path.join(
    DATA_ROOT,
    "5G-production-dataset (1)", "5G-production-dataset (1)", "5G-production-dataset",
)
LTE_ROOT = os.path.join(DATA_ROOT, "LTE_Dataset (2)", "LTE_Dataset", "Dataset")

# Mode of motion is the primary stratifier the user asked us to respect.
# 5G:  {Driving, Static}    LTE: {bus, car, pedestrian, static, train}
G5_MOTIONS = ["Driving", "Static"]
G5_APPS = ["Amazon_Prime", "Netflix", "Download"]
LTE_MOTIONS = ["bus", "car", "pedestrian", "static", "train"]

# Per-dataset cell-identity column. 5G CellID is a colliding local index;
# RAWCELLID is the true global identity used for handover detection.
CELL_ID_COL = {"5G": "RAWCELLID", "LTE": "CellID"}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")

# --------------------------------------------------------------------------
# Event / labelling constants  (tau values are swept in run_ablations.py)
# --------------------------------------------------------------------------
# Prediction lead time. The lead-time sweep (run_leadsweep.py,
# outputs/leadtime_sweep.csv) shows F1/AUC are highest at a 1 s lead and degrade
# gracefully to 2.5 s, then fall sharply at 3 s+. At the 1 Hz sampling of these
# traces a 1.0 s and a 1.5 s target select the SAME pre-handover sample, so the
# accuracy optimum is really a 1 s lead. We operate at 2.0 s: it lands on a real
# sample (exactly two steps back, no sub-sample ambiguity), gives a more
# actionable Near-RT-RIC warning, and costs only ~0.03 F1 on 5G / ~0.05 F1 on LTE
# versus the 1 s optimum. The window brackets the target by +/-1 s (matching the
# sweep's per-lead window), so this config reproduces the sweep's 2.0 s row.
PREDICT_WIN_LO = 1.0    # s, lower edge of the pre-handover window (= 2.0 - 1.0)
PREDICT_WIN_HI = 3.0    # s, upper edge of the pre-handover window (= 2.0 + 1.0)
PREDICT_TARGET = 2.0    # s, operating lead time (sampling-faithful at 1 Hz)
RSRP_STD_LOOKBACK = 5   # samples for the backward RSRP standard deviation
NEG_POS_RATIO = 2       # negatives : positives
NEG_GUARD_SEC = 10      # a negative must be >= this many seconds from any HO

PINGPONG_TAU_INTRA = 5  # s, intra-RAT dwell threshold (TR 36.839-inspired)
PINGPONG_TAU_INTER = 3  # s, inter-RAT dwell threshold
PINGPONG_OSC_K = 3      # >= K cell changes ...
PINGPONG_OSC_CELLS = 2  # ... among <= this many cells, within the osc window
PINGPONG_OSC_WIN = 3    # s, oscillation observation half-window

# --------------------------------------------------------------------------
# Fixed missing-value sentinels (CONSTANTS, never fit on data -> leakage-safe).
# Dead-signal values for radio features; 0 for the rest as an out-of-range mark.
# --------------------------------------------------------------------------
SENTINEL = {
    "rsrp": -140.0, "rsrq": -20.0, "nrx_rsrp": -140.0, "nrx_rsrq": -20.0,
}
SENTINEL_DEFAULT = 0.0

# --------------------------------------------------------------------------
# Model hyperparameters (fixed a priori; not tuned per fold)
# --------------------------------------------------------------------------
SEED = 42
DT_MIN_LEAF = 10
DT_MAX_LEAF_NODES = 31   # MaxNumSplits=30 -> <=31 leaves (sklearn best-first)

# Canonical feature names produced by features.build_feature_vector
FEATURES_SERVING = [
    "rsrp", "rsrq", "snr", "cqi", "rssi",
    "rsrp_delta", "rsrq_delta", "rsrp_std_before",
    "speed", "serving_distance", "serving_distance_delta", "dist_missing",
    "network_mode_num",
]
FEATURES_NRX = ["nrx_rsrp", "nrx_rsrq", "nrx_margin", "nrx_missing"]
FEATURES_PROPOSED = FEATURES_SERVING + FEATURES_NRX
