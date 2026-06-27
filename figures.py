"""
Figure generation (winner-led).

Reads the result CSVs and renders MDPI/IEEE-friendly vector figures:
  fig_model_comparison_<ds>.pdf  - F1 per model with 95% CI, winner highlighted

Run:  py -3.12 figures.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

FIG = os.path.join(config.OUTPUT_DIR, "figs")
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 130})


def _ci(s):
    if isinstance(s, str) and s.startswith("["):
        a, b = s.strip("[]").split(",")
        return float(a), float(b)
    return np.nan, np.nan


def model_comparison(ds):
    p = os.path.join(config.OUTPUT_DIR, f"results_{ds}.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    ci = df["F1_CI"].map(_ci)
    df["lo"] = [c[0] for c in ci]
    df["hi"] = [c[1] for c in ci]
    df = df.sort_values("F1")
    err = np.vstack([df["F1"] - df["lo"].fillna(df["F1"]),
                     df["hi"].fillna(df["F1"]) - df["F1"]])
    colors = ["#c44e52" if "WINNER" in m else
              ("#999999" if m in ("A3+B2_rule", "GaussianNB") else "#4c72b0")
              for m in df["model"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(df["model"], df["F1"], xerr=err, color=colors, capsize=3)
    for y, (f, a) in enumerate(zip(df["F1"], df["AUC"])):
        ax.text(f + 0.012, y, f"{f:.3f} (AUC {a:.3f})", va="center", fontsize=8)
    ax.set_xlabel("F1 (95% CI)"); ax.set_xlim(0, 1.0)
    ax.set_title(f"{ds}: handover-prediction model comparison (LOTO)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"fig_model_comparison_{ds}.pdf"))
    fig.savefig(os.path.join(FIG, f"fig_model_comparison_{ds}.png")); plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    for ds in ("5G", "LTE"):
        model_comparison(ds)
    print(f"Figures written to {FIG}")


if __name__ == "__main__":
    main()
