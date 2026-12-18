"""Forecast accuracy metrics and sliced reports."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / max(y.sum(), 1e-9))


def bias(y, p) -> float:
    """Signed: >0 means over-forecast."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float((p - y).sum() / max(y.sum(), 1e-9))


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def smape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = (np.abs(y) + np.abs(p)) / 2
    return float(np.mean(np.where(d == 0, 0, np.abs(y - p) / np.where(d == 0, 1, d))))


def pinball(y, q, alpha) -> float:
    y, q = np.asarray(y, float), np.asarray(q, float)
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def summary(y, p) -> dict:
    return {"WAPE": wape(y, p), "MAE": mae(y, p), "RMSE": rmse(y, p), "sMAPE": smape(y, p), "Bias": bias(y, p)}


def interval_report(y, lo, hi, nominal=0.8) -> dict:
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    return {"nominal": nominal, "coverage": float(np.mean((y >= lo) & (y <= hi))),
            "mean_width": float(np.mean(hi - lo))}


def by_group(df: pd.DataFrame, group, pred_cols: list[str], y="y") -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(group, observed=True):
        row = {"group": k, "n": len(g), "volume": g[y].sum()}
        for c in pred_cols:
            row[f"WAPE_{c}"] = wape(g[y], g[c])
        rows.append(row)
    return pd.DataFrame(rows)


def festival_slices(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks for business-critical periods."""
    near = lambda c, a, b: df[c].between(a, b)  # noqa: E731
    return {
        "Diwali window (-10..+5d)": near("off_diwali", -10, 5),
        "Dhanteras (-1..+1d)": near("off_dhanteras", -1, 1),
        "Raksha Bandhan (-5..+1d)": near("off_raksha_bandhan", -5, 1),
        "Ganesh Chaturthi (-3..+5d)": near("off_ganesh_chaturthi", -3, 5),
        "Navratri-Dussehra (0..+10d)": near("off_navratri_start", 0, 10),
        "Eid-ul-Fitr (-7..+1d)": near("off_eid_ul_fitr", -7, 1),
        "Holi (-6..+1d)": near("off_holi", -6, 1),
        "Akshaya Tritiya (-2..+1d)": near("off_akshaya_tritiya", -2, 1),
        "Wedding season": df["is_wedding_season"] == 1,
        "Off-season (Chaturmas/Kharmas/Adhik)": df["is_wedding_season"] == 0,
        "Pitru Paksha": df["is_pitru_paksha"] == 1,
        "Regular days (no festival within 10d)": df["fest_offset_nearest"].abs().fillna(99) > 10,
    }
