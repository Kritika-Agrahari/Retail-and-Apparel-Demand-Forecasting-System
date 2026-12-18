"""
Leakage-free feature engineering.

Forecast set-up
---------------
Direct multi-horizon forecast, horizon H = 28 days: at forecast origin T we predict every
day T+1 ... T+28.  To make that possible without recursion, EVERY feature derived from the
target (units_sold) for day t only uses observations dated <= t - H.  So the same feature
code serves training, back-testing and production forecasting.

Three kinds of columns
----------------------
1. target-derived  : lags / rolling stats / festival-aligned lags  -> all shifted by >= H
2. known-in-advance: calendar (Gregorian + Hindu), planned promo/price, regime flags
3. static          : city / region / category

Leakage rules enforced here (and tested in tests/test_leakage.py)
-----------------------------------------------------------------
* no feature at date t depends on y at any date > t - H
* no statistics are computed over the whole dataset (no global mean / scaling / target encoding)
* categorical levels are fixed from the training period (see model.py)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import calendar_india as ci

HORIZON = 28
LAGS = (28, 35, 42, 56, 364)
ROLL_WINDOWS = (7, 14, 28, 56, 112)
STATIC_CATS = ["city", "region", "category"]
COVARIATES = ["promo", "discount", "log_price", "covid_regime"]

TARGET_FEATURES = ([f"lag_{l}" for l in LAGS] + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
                   + ["roll_std_28", "roll_max_28", "level_365", "dow_mean_8w", "mom_7_28", "mom_28_112",
                      "zero_share_56", "lag_364_scaled", "lag_fest_aligned", "lag_fest_aligned_scaled"])
# the festival-aligned pair is part of the Indian-calendar approach
INDIA_TARGET_FEATURES = ["lag_fest_aligned", "lag_fest_aligned_scaled"]


def covid_regime(dates: pd.DatetimeIndex) -> np.ndarray:
    """Known historic regime flag (0 normal, 1 national lockdown, 2 restrictions / 2nd wave)."""
    d = dates.values.astype("datetime64[D]")
    r = np.zeros(len(d), int)
    r[(d >= np.datetime64("2020-06-01")) & (d <= np.datetime64("2021-03-31"))] = 2
    r[(d >= np.datetime64("2021-06-16")) & (d <= np.datetime64("2021-09-15"))] = 2
    r[(d >= np.datetime64("2020-03-25")) & (d <= np.datetime64("2020-05-31"))] = 1
    r[(d >= np.datetime64("2021-04-10")) & (d <= np.datetime64("2021-06-15"))] = 1
    return r


def _take(arr: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """arr[pos[i], :] with NaN for pos < 0."""
    out = np.full(arr.shape, np.nan)
    ok = pos >= 0
    out[ok] = arr[pos[ok]]
    return out


def make_series_id(df: pd.DataFrame) -> pd.Series:
    return df["store_id"].astype(str) + "|" + df["category"].astype(str)


def build_features(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """
    df: standard-schema frame. For forecasting, append future rows with units_sold = NaN
        (and planned promo / price if known).
    Returns one row per input row with `y` and all feature columns (superset: callers pick
    subsets via the *_FEATURES lists / feature_sets()).
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    assert min(LAGS) >= horizon, "all target lags must be >= forecast horizon (leakage guard)"
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["series_id"] = make_series_id(df)
    dates = pd.date_range(df.date.min(), df.date.max(), freq="D")
    T = len(dates)

    Y = (df.pivot(index="date", columns="series_id", values="units_sold").reindex(dates))
    cols = list(Y.columns)
    Yv = Y.values.astype(float)
    S = len(cols)

    # ---------- target-derived features (all shifted >= horizon) ----------
    base = Y.shift(horizon)  # information available at forecast origin for day t
    F: dict[str, np.ndarray] = {}
    for l in LAGS:
        F[f"lag_{l}"] = Y.shift(l).values
    for w in ROLL_WINDOWS:
        F[f"roll_mean_{w}"] = base.rolling(w, min_periods=max(3, w // 2)).mean().values
    F["roll_std_28"] = base.rolling(28, min_periods=14).std().values
    F["roll_max_28"] = base.rolling(28, min_periods=14).max().values
    F["level_365"] = base.rolling(365, min_periods=180).mean().values
    first = int(np.ceil(horizon / 7) * 7)  # smallest multiple of 7 >= horizon => same weekday as t
    F["dow_mean_8w"] = np.nanmean(np.stack([Y.shift(first + 7 * k).values for k in range(8)]), axis=0)
    eps = 1e-6
    F["mom_7_28"] = F["roll_mean_7"] / (F["roll_mean_28"] + eps)
    F["mom_28_112"] = F["roll_mean_28"] / (F["roll_mean_112"] + eps)
    F["zero_share_56"] = base.eq(0).astype(float).where(base.notna()).rolling(56, min_periods=14).mean().values
    m56 = F["roll_mean_56"]
    F["lag_364_scaled"] = F["lag_364"] * np.clip(m56 / (np.roll(m56, 364, axis=0) + eps), 0.3, 3.0)
    F["lag_364_scaled"][:364] = np.nan

    # festival-aligned look-back (same position relative to the same festival last year)
    lag_days = ci.festival_alignment(dates).values.astype(int)
    assert lag_days.min() >= horizon, "festival-aligned lag would leak future information"
    pos = np.arange(T) - lag_days
    aligned = np.nanmean(np.stack([_take(Yv, pos - 1), _take(Yv, pos), _take(Yv, pos + 1)]), axis=0) \
        if T else np.empty((0, S))
    F["lag_fest_aligned"] = aligned
    m56_al = _take(m56, pos)
    F["lag_fest_aligned_scaled"] = aligned * np.clip(m56 / (m56_al + eps), 0.3, 3.0)

    # ---------- to long format ----------
    long = pd.DataFrame({"date": np.repeat(dates.values, S), "series_id": np.tile(cols, T)})
    for k, v in F.items():
        long[k] = v.ravel(order="C")
    keep = df[["date", "series_id", "store_id", "city", "region", "category", "units_sold"]
              + [c for c in ("promo", "price", "list_price") if c in df.columns]]
    out = keep.merge(long, on=["date", "series_id"], how="left").rename(columns={"units_sold": "y"})

    # ---------- known-in-advance covariates ----------
    out["promo"] = out["promo"].fillna(0).astype(int) if "promo" in out else 0
    if "price" in out and "list_price" in out:
        out["discount"] = (1 - out["price"] / out["list_price"]).clip(0, 0.9)
        out["log_price"] = np.log(out["price"].clip(lower=1e-3))
    else:
        out["discount"], out["log_price"] = 0.0, np.nan
    out["covid_regime"] = covid_regime(pd.DatetimeIndex(out["date"]))

    # ---------- calendar ----------
    cal = ci.calendar_frame(pd.DatetimeIndex(sorted(out["date"].unique())))
    cal.index.name = "date"
    out = out.merge(cal.reset_index(), on="date", how="left")
    return out.sort_values(["series_id", "date"]).reset_index(drop=True)


def feature_sets() -> dict[str, list[str]]:
    """Named feature groups; the ablation study toggles the Indian-calendar group."""
    g = ci.CALENDAR_GREGORIAN
    shared_lags = [f for f in TARGET_FEATURES if f not in INDIA_TARGET_FEATURES]
    india = ci.CALENDAR_INDIA + INDIA_TARGET_FEATURES
    return {
        "gregorian_calendar": g,
        "india_calendar": india,
        "target_lags": shared_lags,
        "covariates": COVARIATES,
        "static": STATIC_CATS,
        "ALL_INDIA": STATIC_CATS + COVARIATES + g + shared_lags + india,
        "ALL_GREGORIAN_ONLY": STATIC_CATS + COVARIATES + g + shared_lags,
    }
