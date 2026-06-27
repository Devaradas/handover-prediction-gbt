"""
Cross-validation splitters for stratified, leakage-safe evaluation.

  - LOTO  : leave one trace out  (the paper's protocol; default)
  - LOOO  : leave one operator out (cross-operator transfer)
  - LOMO  : leave one motion-mode out (cross-mobility transfer; the user's focus)

All are special cases of leave-one-group-out over a chosen grouping column.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def leave_one_group_out(groups):
    """Yield (group_value, train_mask, test_mask) for each unique group, in order."""
    groups = np.asarray(groups, dtype=object)
    seen = []
    for g in groups:
        if g not in seen:
            seen.append(g)
    for g in seen:
        test = (groups == g)
        yield g, ~test, test


def split_by(df: pd.DataFrame, column: str):
    """Convenience wrapper: leave-one-out over df[column]."""
    yield from leave_one_group_out(df[column].to_numpy(dtype=object))


# Named protocols ----------------------------------------------------------
def loto(df):
    yield from split_by(df, "trace_id")


def looo(df):
    yield from split_by(df, "operator")


def lomo(df):
    yield from split_by(df, "motion")
