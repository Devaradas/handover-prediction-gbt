"""
Data ingestion and schema harmonisation for the two drive-test datasets.

The 5G and LTE sets have different columns (5G: RAWCELLID, PING*, NetworkMode in
{5G,LTE,HSPA+,UMTS}; LTE: CellID, ServingCell_Distance). This module maps both
onto a single canonical per-row schema so every downstream stage is dataset
agnostic, while recording the mode of motion, operator and RAT for stratified
evaluation.
"""
from __future__ import annotations

import datetime as _dt
import glob
import os

import numpy as np
import pandas as pd

import config

_EPOCH = _dt.datetime(1970, 1, 1)


# --------------------------------------------------------------------------
# Small pure helpers (unit-tested)
# --------------------------------------------------------------------------
def parse_timestamp(s: str) -> float:
    """'YYYY.MM.DD_HH.MM.SS' -> seconds since 1970 (naive UTC, tz-independent)."""
    d, t = s.strip().split("_")
    y, mo, da = (int(x) for x in d.split("."))
    h, mi, se = (int(x) for x in t.split("."))
    return (_dt.datetime(y, mo, da, h, mi, se) - _EPOCH).total_seconds()


def rat_tier(mode):
    """Coarse RAT generation used for inter-RAT detection. None if unknown."""
    if mode is None:
        return None
    m = str(mode).upper().strip()
    if not m or m == "NAN":
        return None
    if "5G" in m or "NR" in m:
        return "5G"
    if "LTE" in m or m == "4G":
        return "4G"
    if any(k in m for k in ("UMTS", "WCDMA", "HSPA", "HSDPA", "HSUPA", "3G")):
        return "3G"
    if any(k in m for k in ("GPRS", "EDGE", "GSM", "2G")):
        return "2G"
    return None


_NM_NUM = {
    "GPRS": 0, "EDGE": 0, "GSM": 0,
    "UMTS": 1, "WCDMA": 1,
    "HSUPA": 2, "HSDPA": 2, "HSPA": 2,
    "HSPA+": 3,
    "LTE": 4, "LTE-A": 4, "LTE+": 4,
    "5G": 5, "NR": 5, "5G-NR": 5,
}


def network_mode_num(mode):
    """Ordinal encoding, monotone by generation. NaN if unknown."""
    if mode is None:
        return np.nan
    return float(_NM_NUM.get(str(mode).upper().strip(), np.nan))


# --------------------------------------------------------------------------
# File discovery
# --------------------------------------------------------------------------
def _operator_from_name(path: str) -> str:
    base = os.path.basename(path)
    return base[0] if base[:2] in ("A_", "B_") else "X"


def discover_files(dataset: str):
    """Return a list of dicts: {path, dataset, operator, motion, app}."""
    out = []
    if dataset == "5G":
        for app in config.G5_APPS:
            for motion in config.G5_MOTIONS:
                base = os.path.join(config.G5_ROOT, app, motion)
                for p in glob.glob(os.path.join(base, "**", "*.csv"), recursive=True):
                    if "__MACOSX" in p:
                        continue
                    out.append(dict(path=p, dataset="5G", operator=_operator_from_name(p),
                                    motion=motion, app=app))
    elif dataset == "LTE":
        for motion in config.LTE_MOTIONS:
            base = os.path.join(config.LTE_ROOT, motion)
            for p in glob.glob(os.path.join(base, "**", "*.csv"), recursive=True):
                if "__MACOSX" in p:
                    continue
                out.append(dict(path=p, dataset="LTE", operator=_operator_from_name(p),
                                motion=motion, app="na"))
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    return sorted(out, key=lambda d: d["path"])


# --------------------------------------------------------------------------
# Canonical loading
# --------------------------------------------------------------------------
_CANON_NUM = ["Longitude", "Latitude", "Speed", "RSRP", "RSRQ", "SNR", "CQI",
              "RSSI", "DL_bitrate", "UL_bitrate", "NRxRSRP", "NRxRSRQ",
              "ServingCell_Distance"]


def load_trace(meta: dict) -> pd.DataFrame:
    """Load one CSV into the canonical schema, sorted by time within the trace."""
    df = pd.read_csv(meta["path"], na_values=["-", ""], low_memory=False)
    cell_col = config.CELL_ID_COL[meta["dataset"]]

    out = pd.DataFrame()
    out["time_sec"] = df["Timestamp"].astype(str).map(parse_timestamp)
    out["cell_id"] = pd.to_numeric(df.get(cell_col), errors="coerce")
    nm = df.get("NetworkMode")
    out["network_mode"] = nm.astype(str) if nm is not None else "NA"
    out["rat_tier"] = out["network_mode"].map(rat_tier)
    out["network_mode_num"] = out["network_mode"].map(network_mode_num)

    for canon, col in [("rsrp", "RSRP"), ("rsrq", "RSRQ"), ("snr", "SNR"),
                       ("cqi", "CQI"), ("rssi", "RSSI"), ("speed", "Speed"),
                       ("dl_bitrate", "DL_bitrate"), ("ul_bitrate", "UL_bitrate"),
                       ("nrx_rsrp", "NRxRSRP"), ("nrx_rsrq", "NRxRSRQ"),
                       ("serving_distance", "ServingCell_Distance")]:
        out[canon] = pd.to_numeric(df.get(col), errors="coerce") if col in df else np.nan

    out["state"] = df.get("State").astype(str) if "State" in df else "NA"

    out["dataset"] = meta["dataset"]
    out["operator"] = meta["operator"]
    out["motion"] = meta["motion"]
    out["app"] = meta["app"]
    out["trace_id"] = f"{meta['dataset']}|{meta['motion']}|{meta['operator']}|" \
                      f"{os.path.splitext(os.path.basename(meta['path']))[0]}"

    out = out.sort_values("time_sec", kind="stable").reset_index(drop=True)
    return out


def load_all(datasets=("5G", "LTE")) -> pd.DataFrame:
    """Concatenate every trace of the requested datasets into one long frame."""
    frames = []
    for ds in datasets:
        for meta in discover_files(ds):
            try:
                frames.append(load_trace(meta))
            except Exception as e:  # noqa: BLE001 - report and skip unreadable files
                print(f"  WARN: failed to load {meta['path']}: {e}")
    if not frames:
        raise RuntimeError("no traces loaded")
    return pd.concat(frames, ignore_index=True)


def trace_arrays(trace: pd.DataFrame) -> dict:
    """Convert one trace frame to the dict-of-arrays consumed by features."""
    cols = ["rsrp", "rsrq", "snr", "cqi", "rssi", "speed", "serving_distance",
            "network_mode_num", "cell_id", "time_sec", "nrx_rsrp", "nrx_rsrq"]
    return {c: trace[c].to_numpy(dtype=float) for c in cols}
