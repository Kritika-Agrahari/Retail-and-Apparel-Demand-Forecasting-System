"""Production inference: forecast the next `horizon` days (<= 28) from a history frame."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import model as M
from .features import build_features

SERIES_KEYS = ["store_id", "city", "region", "category"]


def make_future_rows(history: pd.DataFrame, horizon: int, planned: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    One row per series for each of the next `horizon` days. Target = NaN.
    Planned promo/price default to 'no promotion at list price'. To forecast a promotion,
    pass `planned` with columns [store_id, category, date, promo, price] (list_price is kept).
    """
    last = history["date"].max()
    days = pd.date_range(last + pd.Timedelta(days=1), periods=horizon, freq="D")
    base = history.sort_values("date").groupby(SERIES_KEYS, as_index=False).tail(1)
    fut = base.loc[base.index.repeat(len(days)), SERIES_KEYS + [c for c in ("list_price",) if c in base]].copy()
    fut["date"] = np.tile(days.values, len(base))
    fut["units_sold"] = np.nan
    fut["promo"] = 0
    fut["price"] = fut["list_price"] if "list_price" in fut else np.nan
    if planned is not None:
        fut = fut.drop(columns=["promo", "price"]).merge(
            planned[["store_id", "category", "date", "promo", "price"]], on=["store_id", "category", "date"], how="left")
        fut["promo"] = fut["promo"].fillna(0).astype(int)
        fut["price"] = fut["price"].fillna(fut["list_price"])
    return fut


def forecast(history: pd.DataFrame, bundle: dict, horizon: int = C.HORIZON, planned: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return date, series keys, forecast, p10, p90 for every series."""
    if not 1 <= horizon <= bundle.get("horizon", C.HORIZON):
        raise ValueError(f"horizon must be in 1..{bundle.get('horizon', C.HORIZON)} (model was built for that).")
    hist = history.dropna(subset=["units_sold"]).copy()
    last = hist["date"].max()
    fut = make_future_rows(hist, horizon, planned)
    cols = [c for c in hist.columns if c in fut.columns or c == "units_sold"]
    X = build_features(pd.concat([hist[cols], fut[cols]], ignore_index=True))
    Xf = X[X["date"] > last].copy()
    # leakage guard: no future row may carry a target value
    assert Xf["y"].isna().all()
    Mf = M.to_matrix(Xf, bundle["features"], bundle["cat_levels"])
    Xf["forecast"] = M.predict_point(bundle["point"], Mf)
    Xf["p10"] = np.minimum(np.maximum(M.predict_point(bundle["q10"], Mf), 0), Xf["forecast"])
    Xf["p90"] = np.maximum(M.predict_point(bundle["q90"], Mf), Xf["forecast"])
    out = Xf[["date", "store_id", "city", "region", "category", "forecast", "p10", "p90"]].copy()
    out[["forecast", "p10", "p90"]] = out[["forecast", "p10", "p90"]].round(1)
    return out.sort_values(["city", "category", "date"]).reset_index(drop=True)
