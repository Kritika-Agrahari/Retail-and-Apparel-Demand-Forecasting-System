"""LightGBM point + quantile models with train-only categorical levels and safe persistence."""
from __future__ import annotations

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from .features import STATIC_CATS


def fit_category_levels(X_train: pd.DataFrame) -> dict[str, list[str]]:
    """Category levels are learned from the TRAINING period only (unseen levels -> NaN at predict time)."""
    return {c: sorted(X_train[c].astype(str).unique()) for c in STATIC_CATS}


def to_matrix(X: pd.DataFrame, features: list[str], levels: dict[str, list[str]]) -> pd.DataFrame:
    M = X[features].copy()
    for c in STATIC_CATS:
        if c in M:
            M[c] = pd.Categorical(M[c].astype(str), categories=levels[c])
    return M


def _t(y, target):
    return np.log1p(y) if target == "log1p" else np.asarray(y, float)


def _inv(p, target):
    return np.clip(np.expm1(p), 0, None) if target == "log1p" else np.clip(p, 0, None)


def fit_point(Xtr, ytr, Xva=None, yva=None, spec: dict | None = None, n_estimators: int | None = None):
    """Fit one LightGBM point model. With a validation set: early stopping; without: fixed n_estimators."""
    spec = dict(spec or C.CANDIDATES["log_l2_63"])
    target = spec.pop("target")
    params = {**C.COMMON_PARAMS, **spec}
    if n_estimators:
        params["n_estimators"] = int(n_estimators)
    m = lgb.LGBMRegressor(**params)
    if Xva is not None and n_estimators is None:
        m.fit(Xtr, _t(ytr, target), eval_set=[(Xva, _t(yva, target))],
              callbacks=[lgb.early_stopping(C.EARLY_STOP, verbose=False)])
    else:
        m.fit(Xtr, _t(ytr, target))
    m.target_ = target
    return m


def best_iters(m) -> int:
    return int(m.best_iteration_ or m.n_estimators)


def predict_point(m, X) -> np.ndarray:
    return _inv(m.predict(X, num_iteration=m.best_iteration_ or None), m.target_)


def fit_quantile(Xtr, ytr, alpha, Xva=None, yva=None, spec=None, n_estimators=None):
    """Quantile model on log1p(units); quantiles are invariant to the monotone log1p transform."""
    base = dict(spec or C.CANDIDATES["log_l2_63"])
    base.pop("target", None)
    base.pop("objective", None)
    params = {**C.COMMON_PARAMS, **base, "objective": "quantile", "alpha": alpha}
    if n_estimators:
        params["n_estimators"] = int(n_estimators)
    m = lgb.LGBMRegressor(**params)
    if Xva is not None and n_estimators is None:
        m.fit(Xtr, np.log1p(ytr), eval_set=[(Xva, np.log1p(yva))],
              callbacks=[lgb.early_stopping(C.EARLY_STOP, verbose=False)])
    else:
        m.fit(Xtr, np.log1p(ytr))
    m.target_ = "log1p"
    return m


def save_bundle(path, **kw):
    joblib.dump(kw, path, compress=3)


def load_bundle(path) -> dict:
    return joblib.load(path)


def feature_importance(m, features: list[str]) -> pd.DataFrame:
    imp = m.booster_.feature_importance(importance_type="gain")
    df = pd.DataFrame({"feature": features, "gain": imp})
    df["share"] = df["gain"] / df["gain"].sum()
    return df.sort_values("gain", ascending=False).reset_index(drop=True)
