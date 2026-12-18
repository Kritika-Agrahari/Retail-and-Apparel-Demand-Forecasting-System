"""Chronological splitting with an embargo gap - never random, never shuffled."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _d(x):
    return pd.Timestamp(x)


def split_masks(X: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    train  : [data_start + warm-up, val_start - 1 - embargo]     (fit + early-stopping *train* side)
    val    : [val_start, test_start - 1]                          (early stopping / model selection)
    refit  : [data_start + warm-up, test_start - 1 - embargo]     (train+val refit, scored once on test)
    test   : [test_start, end]                                    (touched exactly once, at the very end)
    full   : everything with a known target                       (production model)
    """
    has_y = X["y"].notna().values
    first = X["date"].min() + pd.Timedelta(days=C.WARMUP_DAYS)
    emb = pd.Timedelta(days=C.EMBARGO_DAYS)
    d = X["date"]
    m = {
        "train": (d >= first) & (d <= _d(C.VAL_START) - pd.Timedelta(days=1) - emb),
        "val": (d >= _d(C.VAL_START)) & (d < _d(C.TEST_START)),
        "refit": (d >= first) & (d <= _d(C.TEST_START) - pd.Timedelta(days=1) - emb),
        "test": d >= _d(C.TEST_START),
        "full": d >= first,
    }
    m = {k: (v.values & has_y) for k, v in m.items()}
    assert_no_overlap(X, m["train"], m["val"])
    assert_no_overlap(X, m["refit"], m["test"])
    return m


def assert_no_overlap(X: pd.DataFrame, fit_mask: np.ndarray, eval_mask: np.ndarray, embargo: int = C.EMBARGO_DAYS):
    """Hard check: the fitted period must end at least `embargo` days before the evaluated one starts."""
    gap = (X.loc[eval_mask, "date"].min() - X.loc[fit_mask, "date"].max()).days
    assert gap > embargo, f"train/eval gap {gap}d <= embargo {embargo}d -> temporal leakage"


def walk_forward_folds(X: pd.DataFrame, n_folds: int = 4, fold_months: int = 6, end="2025-06-30"):
    """Expanding-window folds that all lie *before* the final test period."""
    emb = pd.Timedelta(days=C.EMBARGO_DAYS)
    first = X["date"].min() + pd.Timedelta(days=C.WARMUP_DAYS)
    has_y = X["y"].notna().values
    ends = [_d(end) - pd.DateOffset(months=fold_months * i) for i in range(n_folds)][::-1]
    folds = []
    for e in ends:
        s = e - pd.DateOffset(months=fold_months) + pd.Timedelta(days=1)
        tr = (X["date"] >= first) & (X["date"] <= s - pd.Timedelta(days=1) - emb)
        te = (X["date"] >= s) & (X["date"] <= e)
        folds.append((f"{s.date()}..{e.date()}", (tr.values & has_y), (te.values & has_y)))
    for _, tr, te in folds:
        assert_no_overlap(X, tr, te)
    return folds
