import numpy as np
import pandas as pd
import pytest

from demand_india import model as M
from demand_india.features import build_features, feature_sets
from demand_india.forecast import forecast, make_future_rows


def test_future_rows_have_no_target(raw):
    fut = make_future_rows(raw, 28)
    assert fut["units_sold"].isna().all() and fut["date"].min() == raw["date"].max() + pd.Timedelta(days=1)
    assert fut.groupby(["store_id", "category"]).size().eq(28).all()


def test_forecast_smoke_and_horizon_guard(raw):
    X = build_features(raw)
    feats = feature_sets()["ALL_INDIA"]
    tr = X[(X.date >= "2019-01-01") & X.y.notna()]
    lv = M.fit_category_levels(tr)
    spec = {"target": "log1p", "objective": "regression", "num_leaves": 15, "min_child_samples": 50}
    kw = dict(spec=spec, n_estimators=30)
    Mtr = M.to_matrix(tr, feats, lv)
    bundle = dict(point=M.fit_point(Mtr, tr.y, **kw), q10=M.fit_quantile(Mtr, tr.y, 0.1, **kw),
                  q90=M.fit_quantile(Mtr, tr.y, 0.9, **kw), features=feats, cat_levels=lv, horizon=28)
    out = forecast(raw, bundle, horizon=28)
    assert len(out) == raw.groupby(["store_id", "category"]).ngroups * 28
    assert (out.p10 <= out.forecast).all() and (out.forecast <= out.p90).all() and (out.forecast >= 0).all()
    with pytest.raises(ValueError):
        forecast(raw, bundle, horizon=60)
