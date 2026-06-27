# Multi-RAT Proactive Handover Prediction Pipeline

A leakage-safe, reproducible pipeline for proactive handover prediction on two
real drive-test datasets (5G NR and LTE), respecting modes of motion. It runs a
model bake-off across eight learners and a 3GPP A3/B2 rule under leave-one-trace-out
cross-validation, adds causal reduction-style features, and evaluates everything
with confidence intervals and paired significance tests.

## What is here

| File | Role |
|---|---|
| `config.py` | All constants: dataset roots, window/ping-pong/tau, hyperparameters, feature lists, sentinels |
| `dataio.py` | Canonical loader unifying both schemas (RAWCELLID vs CellID; RAT tiers; motion/operator tags) |
| `features.py` | Causal, within-trace base feature engineering (no future leakage) |
| `features_rich.py` | Causal reduction-style rich features (lags + rolling mean/std/slope at several time scales) |
| `labeling.py` | Handover detection, pre-window events, ping-pong labelling, negative sampling |
| `imputation.py` | Missing-value strategies (constant sentinel + causal forward-fill) |
| `verify.py` | Real-data leakage gate (corrupt-the-future causality probe) |
| `splits.py` | LOTO / Leave-One-Operator-Out / Leave-One-Motion-Out |
| `metrics.py` | Bootstrap CIs, DeLong AUC CI, paired Wilcoxon |
| `model.py` | Model zoo (LightGBM/RF/XGBoost/HistGBM/LogReg/SVM/NB/CART) + LOTO runner + inter-RAT A3+B2 rule |
| `build_dataset.py` | Build events + per-dataset training tables |
| `run_models.py` | Model bake-off, selects the best model |
| `run_rich.py` | Full model zoo + A3+B2 on rich-86 features at pre-registered hyperparameters; feature-set ablation vs base-17 |
| `run_imputation.py` | Imputation head-to-head: sentinel vs mean / median / model / causal forward-fill |
| `run_leadsweep.py` | Prediction-lead-time sweep |
| `run_ablations.py` | NRx lift, missingness, per-motion, LOMO/LOOO, tau/ratio sweeps, permutation importance |
| `run_kpis.py` | Dataset-level KPIs (HOP/HOPP/RLF/Data-Rate) and inference latency |
| `replay.py` | System-level KPI counterfactual (predict-then-control: suppress/advance/leave) + P_fail band |
| `figures.py` | Model-comparison figures |
| `tests/` | 42 unit tests pinning causal / leakage-safe behaviour |

## How to run (Python 3.12)

```
py -3.12 -m pytest tests -q                     # 1. unit tests
py -3.12 verify.py                              # 2. real-data leakage gate
py -3.12 build_dataset.py                       # 3. events + training tables  -> outputs/
py -3.12 run_models.py --datasets 5G LTE        # 4. model bake-off
py -3.12 run_rich.py --datasets 5G LTE          # 5. rich reduction features vs base
py -3.12 run_imputation.py --datasets 5G LTE    # 6. imputation head-to-head
py -3.12 run_leadsweep.py --datasets 5G LTE     # 7. prediction-lead-time sweep
py -3.12 run_ablations.py --datasets 5G LTE     # 8. ablations + sensitivities
py -3.12 run_kpis.py --datasets 5G LTE          # 9. dataset KPIs + latency
py -3.12 replay.py --datasets 5G LTE            # 10. system-level KPI counterfactual
py -3.12 figures.py                             # 11. figures
```

Dependencies: numpy, pandas, scipy, scikit-learn, lightgbm, xgboost, matplotlib,
pytest. Random seed is fixed (`config.SEED = 42`); all splits are deterministic.

## Datasets and modes of motion

- **5G-production** (operator B): motion in {Driving, Static}; NetworkMode interleaves
  5G / LTE / HSPA+ / UMTS within a trace, so inter-RAT handovers are first-class
  (700 of 1,930 genuine 5G-Driving handovers are inter-RAT). Cell identity = RAWCELLID.
- **LTE** (operators A, B): motion in {bus, car, pedestrian, static, train}.
  Cell identity = CellID; ServingCell_Distance present.

A handover is **any serving-cell-id change** (intra + inter-RAT). Static modes have
near-zero handovers, so they function as specificity (false-alarm) tests rather than
recall tests; results are reported per motion mode accordingly.

## Reproducibility and data availability

Raw traces are the public Raca et al. datasets (2018 MMSys LTE; 2020 5G). The code,
fixed seeds, feature definitions, and the leakage verifier in this repository
reproduce all reported results.
