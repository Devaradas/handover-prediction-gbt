"""
Dataset build entry point.

Loads both datasets, extracts handover events with causal features, labels
ping-pongs, samples negatives, and writes the canonical artefacts + a stratified
summary (per dataset / mode of motion / operator / RAT transition).

Run:  py -3.12 build_dataset.py
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

import config
import dataio
import labeling

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)


def main():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    t0 = time.time()
    print("Loading traces from both datasets ...")
    df = dataio.load_all(("5G", "LTE"))
    print(f"  loaded {df['trace_id'].nunique()} traces, {len(df):,} rows "
          f"in {time.time()-t0:.1f}s")

    print("Extracting handover events ...")
    events, dfm = labeling.extract_events(df)
    events.to_csv(os.path.join(config.OUTPUT_DIR, "events.csv"), index=False)

    # ---- stratified summary ------------------------------------------------
    print("\n=== Rows / handovers by dataset and mode of motion ===")
    rows = []
    for (ds, mot), g in dfm.groupby(["dataset", "motion"], sort=False):
        ev = events[(events.dataset == ds) & (events.motion == mot)]
        rows.append(dict(
            dataset=ds, motion=mot,
            traces=g["trace_id"].nunique(), rows=len(g),
            raw_HOs=int(g["is_ho"].sum()),
            valid_events=len(ev),
            pingpong=int(ev["pingpong"].sum()) if len(ev) else 0,
            genuine=int((~ev["pingpong"]).sum()) if len(ev) else 0,
            inter_RAT=int((ev["is_inter_rat"] == 1).sum()) if len(ev) else 0,
        ))
    summ = pd.DataFrame(rows)
    print(summ.to_string(index=False))
    summ.to_csv(os.path.join(config.OUTPUT_DIR, "summary_by_motion.csv"), index=False)

    print("\n=== Totals by dataset ===")
    tot = summ.groupby("dataset")[["traces", "rows", "raw_HOs", "valid_events",
                                   "pingpong", "genuine", "inter_RAT"]].sum()
    print(tot.to_string())

    # ---- assemble supervised training tables -------------------------------
    # Negatives are sampled PER DATASET at the configured ratio, because a model
    # is trained per dataset and per-dataset feature availability differs (5G has
    # no ServingCell_Distance). Sampling globally would skew per-stratum ratios.
    keep = config.FEATURES_PROPOSED + ["label", "trace_id", "dataset", "operator",
                                       "motion", "app"]
    genuine_all = events[~events["pingpong"]].copy()

    def _build(ev_pos, dfm_sub, seed):
        n_pos = len(ev_pos)
        negs = labeling.sample_negatives(dfm_sub, n_pos * config.NEG_POS_RATIO, seed=seed)
        ev_pos = ev_pos.copy(); ev_pos["label"] = "Pending_Handover"
        negs["label"] = "No_Handover"
        return pd.concat([ev_pos.reindex(columns=keep), negs.reindex(columns=keep)],
                         ignore_index=True), n_pos, len(negs)

    print("\nSampling negatives per dataset (ratio "
          f"{config.NEG_POS_RATIO}:1) ...")
    for ds in ("5G", "LTE"):
        ev = genuine_all[genuine_all.dataset == ds]
        sub = dfm[dfm.dataset == ds]
        tbl, npos, nneg = _build(ev, sub, seed=config.SEED)
        path = os.path.join(config.OUTPUT_DIR, f"training_table_{ds}.csv")
        tbl.to_csv(path, index=False)
        print(f"  {ds}: {len(tbl)} rows ({npos} pos / {nneg} neg) -> {os.path.basename(path)}")

    # pooled table (for cross-RAT experiments)
    pooled, npos, nneg = _build(genuine_all, dfm, seed=config.SEED)
    pooled.to_csv(os.path.join(config.OUTPUT_DIR, "training_table.csv"), index=False)
    print(f"  pooled: {len(pooled)} rows ({npos} pos / {nneg} neg) -> training_table.csv")
    genuine = genuine_all
    n_pos = len(genuine_all)

    # ---- inter-RAT transition breakdown (the user's focus) -----------------
    if len(genuine):
        print("\n=== Genuine handovers by RAT transition (from -> to) ===")
        gg = genuine.copy()
        gg["transition"] = gg["rat_from"].astype(str) + " -> " + gg["rat_to"].astype(str)
        print(gg["transition"].value_counts().to_string())

    print(f"\nPhase 1 complete in {time.time()-t0:.1f}s. Artefacts in outputs/.")


if __name__ == "__main__":
    main()
