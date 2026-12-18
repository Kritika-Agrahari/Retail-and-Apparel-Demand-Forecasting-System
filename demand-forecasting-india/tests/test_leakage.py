"""The core guarantee: nothing known only AFTER the forecast origin may influence a feature."""
import numpy as np
import pandas as pd
import pytest

from demand_india import config as C
from demand_india import features as Fm
from demand_india.features import build_features, feature_sets
from demand_india.validation import assert_no_overlap, split_masks, walk_forward_folds


def test_all_lags_respect_horizon():
    assert min(Fm.LAGS) >= Fm.HORIZON


def test_future_targets_cannot_change_past_features(raw):
    """Perturb every target on/after a cutoff; features for dates < cutoff + H must not move."""
    H, cutoff = Fm.HORIZON, pd.Timestamp("2020-06-01")
    A = build_features(raw)
    B_raw = raw.copy()
    rng = np.random.default_rng(0)
    m = B_raw["date"] >= cutoff
    B_raw.loc[m, "units_sold"] = rng.integers(0, 10_000, m.sum())          # garbage future
    B = build_features(B_raw)
    feats = feature_sets()["ALL_INDIA"]
    safe = A["date"] < cutoff + pd.Timedelta(days=H)
    pd.testing.assert_frame_equal(A.loc[safe, feats].reset_index(drop=True),
                                  B.loc[safe, feats].reset_index(drop=True), check_exact=False, rtol=1e-12)
    # sanity: features AFTER cutoff+H *do* change (otherwise the test proves nothing)
    later = A["date"] >= cutoff + pd.Timedelta(days=H + 30)
    assert not np.allclose(A.loc[later, "roll_mean_28"].fillna(0), B.loc[later, "roll_mean_28"].fillna(0))


def test_forecast_rows_with_unknown_target_get_identical_features(raw):
    """Features of a day must not depend on whether later days exist in the frame (production vs training)."""
    full = build_features(raw)
    cut = raw[raw["date"] <= "2020-09-30"]
    part = build_features(cut)
    feats = feature_sets()["ALL_INDIA"]
    f = full[full["date"] <= "2020-09-30"].reset_index(drop=True)
    pd.testing.assert_frame_equal(f[feats], part[feats].reset_index(drop=True), check_exact=False, rtol=1e-12)


def test_splits_are_chronological_with_embargo(raw):
    X = build_features(raw)
    # use the real config on the synthetic sample only if it spans the split dates; otherwise check helper directly
    fit = (X["date"] <= "2019-12-01").values
    ev = (X["date"] >= "2020-01-01").values
    assert_no_overlap(X, fit, ev)
    with pytest.raises(AssertionError):
        assert_no_overlap(X, (X["date"] <= "2019-12-25").values, ev)


def test_config_split_masks_on_full_data():
    from demand_india.data import generate_synthetic
    X = build_features(generate_synthetic(end="2026-11-28", seed=3))
    m = split_masks(X)
    d = X["date"]
    assert d[m["train"]].max() < d[m["val"]].min() - pd.Timedelta(days=C.EMBARGO_DAYS - 1)
    assert d[m["refit"]].max() < d[m["test"]].min() - pd.Timedelta(days=C.EMBARGO_DAYS - 1)
    assert d[m["train"]].min() >= d.min() + pd.Timedelta(days=C.WARMUP_DAYS)
    for _, tr, te in walk_forward_folds(X):
        assert d[tr].max() < d[te].min()
        assert d[te].max() < pd.Timestamp(C.TEST_START)          # CV never touches the test period


def test_categorical_levels_come_from_training_only():
    from demand_india import model as M
    tr = pd.DataFrame({"city": ["A", "B"], "region": ["N", "N"], "category": ["x", "y"]})
    te = pd.DataFrame({"city": ["C"], "region": ["N"], "category": ["x"], "f": [1.0]})
    lv = M.fit_category_levels(tr)
    mat = M.to_matrix(te, ["city", "region", "category", "f"], lv)
    assert mat["city"].isna().all()           # unseen level -> NaN, never silently re-encoded


def test_no_row_uses_its_own_target_as_feature(raw):
    X = build_features(raw)
    feats = feature_sets()["ALL_INDIA"]
    for f in feats:
        if f in X and X[f].dtype.kind in "fi":
            corr = X[["y", f]].dropna()
            if len(corr) and corr[f].std() > 0:
                assert abs(np.corrcoef(corr["y"], corr[f])[0, 1]) < 0.9999, f"{f} is (almost) the target"
