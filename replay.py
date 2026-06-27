"""
System-level KPI replay (the missing middle track).

Dataset KPIs (run_kpis.py) describe the recorded traces. This module instead
asks: if the trained model were in the control loop, what would the KPIs become?
It is a predict-then-control counterfactual, NOT a measurement.

Pipeline:
  1. Out-of-fold predictions for EVERY event (genuine + ping-pong) under LOTO.
  2. A handover-control policy edits the cell timeline:
       - SUPPRESS a ping-pong the model does not flag as a genuine handover
       - ADVANCE a caught genuine handover by the lead time (cut pre-HO Q_out)
       - LEAVE missed / mispredicted events as recorded
  3. Recompute HOP / HOPP / RLF / throughput on the edited timeline and print
     recorded vs counterfactual, with the assumptions stated.

ASSUMPTIONS (optimistic upper bound; printed at run time):
  A1 Suppressing a ping-pong removes its 2 transitions, its near-PP throughput
     dip, and its Q_out exposure during the excursion. Valid only because true
     ping-pongs return to the source cell (we have that cell's signal).
  A2 Advancing a caught handover by the lead removes Q_out time in the
     [t_ho - lead, t_ho] window (assumes the target was ready that early).
  A3 Missed handovers and false fires keep the recorded behaviour.
These cannot be validated without a radio simulator; results are an estimate.

Run:  py -3.12 replay.py --datasets 5G LTE
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import config
import dataio
import labeling
import model as Model
import splits

pd.set_option("display.width", 200)
POS = "Pending_Handover"
QOUT, QOUT_SEC, NEAR = -120.0, 3, 5
LEAD = config.PREDICT_TARGET


def _winner():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                          class_weight="balanced", n_jobs=-1,
                          random_state=config.SEED, verbose=-1)


def predict_events(ds):
    """Out-of-fold winner prediction for every event (genuine + ping-pong)."""
    tbl = pd.read_csv(os.path.join(config.OUTPUT_DIR, f"training_table_{ds}.csv"))
    tbl = tbl[tbl.dataset == ds]
    ev = pd.read_csv(os.path.join(config.OUTPUT_DIR, "events.csv"))
    ev = ev[ev.dataset == ds].copy()
    feats = config.FEATURES_PROPOSED
    ev["pred_ho"] = False
    ev["scored"] = False                          # was this event actually given a model decision?
    for tr in tbl.trace_id.unique():
        train = tbl[tbl.trace_id != tr]
        if train.label.nunique() < 2:
            continue
        Xtr, ytr = Model.prep_xy(train, feats)
        est = _winner().fit(Xtr, ytr)
        m = ev.trace_id == tr
        if m.any():
            Xev, _ = Model.prep_xy(ev[m].assign(label="No_Handover"), feats)
            ev.loc[m, "pred_ho"] = (est.predict(Xev) == POS)
            ev.loc[m, "scored"] = True
    n_unscored = int((~ev["scored"]).sum())
    if n_unscored:
        # An unscored event got no model decision (its trace was absent from the
        # training table); leave it at recorded behaviour rather than letting the
        # pred_ho=False default route a ping-pong into the suppress arm.
        print(f"  note: {n_unscored} {ds} events had no model decision; "
              f"left at recorded behaviour (not suppressed)")
    return ev


def _qout_episode_rows(rsrp):
    """Indices that belong to a sustained (>=QOUT_SEC) Q_out run."""
    below = rsrp <= QOUT
    out = np.zeros(len(rsrp), dtype=bool)
    i = 0
    while i < len(below):
        if below[i]:
            j = i
            while j < len(below) and below[j]:
                j += 1
            if j - i >= QOUT_SEC:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def replay(ds, ev, dfm):
    sub = dfm[dfm.dataset == ds]
    evd = ev[ev.dataset == ds]
    total_rows = len(sub)
    raw_ho = int(sub.is_ho.sum())
    n_pp = int(evd.pingpong.sum())

    # control decisions (only events the model actually SCORED can be controlled)
    pp = evd[evd.pingpong]
    suppressed = pp[pp.scored & ~pp.pred_ho]      # model scored it and did not flag -> suppress
    slipped = pp[pp.pred_ho]                       # model fires -> ping-pong slips through
    genuine = evd[~evd.pingpong]
    caught = genuine[genuine.pred_ho]              # advanced by LEAD (pred_ho implies scored)

    # ---- recorded KPIs ----
    rec_qout = 0
    near_pp_rows = 0
    dl_stable, dl_near_pp = [], []
    pp_times = {t: g.loc[g.pingpong, "t_ho"].to_numpy() for t, g in evd.groupby("trace_id")}
    for tid, g in sub.groupby("trace_id", sort=False):
        rsrp = g["rsrp"].to_numpy(float)
        t = g["time_sec"].to_numpy(float)
        dl = g["dl_bitrate"].to_numpy(float)
        epi = _qout_episode_rows(np.nan_to_num(rsrp, nan=0.0))
        rec_qout += int(epi.sum())
        ho_t = g.loc[g.is_ho, "time_sec"].to_numpy()
        d = np.min(np.abs(t[:, None] - ho_t[None, :]), axis=1) if len(ho_t) else np.full(len(t), 1e9)
        dl_stable += list(dl[d >= 10])
        ppt = pp_times.get(tid, np.array([]))
        if len(ppt):
            dpp = np.min(np.abs(t[:, None] - ppt[None, :]), axis=1)
            dl_near_pp += list(dl[dpp <= NEAR])
            near_pp_rows += int((dpp <= NEAR).sum())

    stable_dl = float(np.nanmean(dl_stable)) if dl_stable else float("nan")
    nearpp_dl = float(np.nanmean(dl_near_pp)) if dl_near_pp else float("nan")

    # ---- counterfactual edits ----
    n_suppressed = len(suppressed)
    n_slipped = len(slipped)
    # HOP: each suppressed ping-pong removes its return transition (1 cell change avoided here,
    # conservative; the out-leg already counted). Use suppressed count as avoided HOs.
    cf_ho = raw_ho - n_suppressed
    # HOPP: ping-pong share. Recorded and counterfactual use the SAME event base
    # (events, minus the suppressed ping-pongs) so the delta is a real change, not a
    # denominator artifact from mixing the event count with the raw HO count.
    n_events = int(evd.shape[0])
    rec_hopp = n_pp / max(n_events, 1)
    cf_hopp = n_slipped / max(n_events - n_suppressed, 1)

    # RLF: remove Q_out rows inside advanced pre-HO windows and suppressed PP windows
    avoided_qout = 0
    for tid, g in sub.groupby("trace_id", sort=False):
        t = g["time_sec"].to_numpy(float)
        rsrp = np.nan_to_num(g["rsrp"].to_numpy(float), nan=0.0)
        epi = _qout_episode_rows(rsrp)
        ct = caught[caught.trace_id == tid]["t_ho"].to_numpy()
        st = suppressed[suppressed.trace_id == tid]["t_ho"].to_numpy()
        win = np.zeros(len(t), dtype=bool)
        for tt in ct:                              # advanced: cut [t_ho-LEAD, t_ho]
            win |= (t >= tt - LEAD) & (t <= tt)
        for tt in st:                              # suppressed PP excursion: +/- NEAR
            win |= np.abs(t - tt) <= NEAR
        avoided_qout += int((epi & win).sum())
    cf_qout = max(rec_qout - avoided_qout, 0)

    # Throughput: lift suppressed-PP near rows from the dip back toward stable
    recovered_frac = (n_suppressed / max(n_pp, 1)) if n_pp else 0.0
    cf_nearpp_dl = nearpp_dl + recovered_frac * (stable_dl - nearpp_dl)

    rows = [
        ("Handovers fired (HOP count)", raw_ho, cf_ho, f"-{n_suppressed} ping-pongs suppressed"),
        ("HOPP (ping-pong share)", f"{rec_hopp*100:.1f}%", f"{cf_hopp*100:.1f}%",
         f"{n_slipped}/{n_pp} ping-pongs still fire (slip through)"),
        ("Q_out rows (RLF proxy)", rec_qout, cf_qout, f"-{avoided_qout} rows in advanced/suppressed windows"),
        ("Mean DL near ping-pong (kbps)", f"{nearpp_dl:.0f}", f"{cf_nearpp_dl:.0f}",
         f"{recovered_frac*100:.0f}% of PP dips recovered toward stable {stable_dl:.0f}"),
    ]
    print(f"\n################## {ds}: recorded vs counterfactual (model in the loop) ##################")
    print(f"  events: {evd.shape[0]} ({n_pp} ping-pong); model suppresses {n_suppressed}, "
          f"lets {n_slipped} slip; catches {len(caught)}/{len(genuine)} genuine")
    print(f"  {'KPI':32s} {'recorded':>14s} {'counterfactual':>16s}   note")
    for name, a, b, note in rows:
        print(f"  {name:32s} {str(a):>14s} {str(b):>16s}   {note}")

    # ---- P_fail sensitivity band for the RLF estimate ----
    # Expected RLF events ~ P_fail x sustained-Q_out exposure. The manuscript's nominal
    # P_fail is 2%; the RELATIVE reduction is invariant to P_fail (it cancels), only the
    # absolute expected-RLF count scales. Sweeping 1-5% shows the conclusion is robust.
    red = (rec_qout - cf_qout) / max(rec_qout, 1)
    print(f"  RLF expected-events under P_fail sweep (RLF = P_fail x sustained Q_out rows):")
    print(f"    {'P_fail':>7s} {'recorded':>10s} {'counterfactual':>16s} {'reduction':>10s}")
    pf_rows = []
    for pf in (0.01, 0.02, 0.03, 0.05):
        rec_rlf, cf_rlf = pf * rec_qout, pf * cf_qout
        print(f"    {pf*100:6.0f}% {rec_rlf:10.2f} {cf_rlf:16.2f} {red*100:9.1f}%")
        pf_rows.append((pf, rec_rlf, cf_rlf))

    return dict(dataset=ds, kpi_rows=rows, rec_qout=rec_qout, cf_qout=cf_qout,
                rlf_reduction=red, pf_rows=pf_rows, n_events=n_events, n_pp=n_pp,
                n_suppressed=n_suppressed, n_slipped=n_slipped,
                n_caught=len(caught), n_genuine=len(genuine))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["5G", "LTE"])
    args = ap.parse_args()
    print("ASSUMPTIONS (optimistic upper bound; estimate, not measurement):")
    print("  A1 suppressing a ping-pong recovers its transitions/throughput/Q_out exposure")
    print("  A2 advancing a caught handover by the lead removes pre-HO Q_out time")
    print("  A3 missed / false-fire events keep recorded behaviour")
    raw = dataio.load_all(tuple(args.datasets))
    events, dfm = labeling.extract_events(raw)
    results = []
    for ds in args.datasets:
        ev = predict_events(ds)
        # carry t_ho/pingpong/dataset back onto predicted events for replay
        results.append(replay(ds, ev, dfm))

    kpi_long, rlf_long = [], []
    for r in results:
        for name, rec, cf, note in r["kpi_rows"]:
            kpi_long.append(dict(dataset=r["dataset"], kpi=name,
                                 recorded=rec, counterfactual=cf, note=note))
        for pf, rec_rlf, cf_rlf in r["pf_rows"]:
            rlf_long.append(dict(dataset=r["dataset"], p_fail=pf,
                                 rec_rlf=round(rec_rlf, 3), cf_rlf=round(cf_rlf, 3),
                                 rlf_reduction=round(r["rlf_reduction"], 4)))
    pd.DataFrame(kpi_long).to_csv(
        os.path.join(config.OUTPUT_DIR, "results_replay_kpi.csv"), index=False)
    pd.DataFrame(rlf_long).to_csv(
        os.path.join(config.OUTPUT_DIR, "results_replay_rlf_sensitivity.csv"), index=False)
    print("\nsaved outputs/results_replay_kpi.csv and "
          "outputs/results_replay_rlf_sensitivity.csv")


if __name__ == "__main__":
    main()
