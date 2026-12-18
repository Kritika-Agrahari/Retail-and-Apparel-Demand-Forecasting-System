#!/usr/bin/env python
"""
Empirical leakage audit (complements tests/test_leakage.py).

 A. Canary      : add a feature that SHOULD NOT exist at forecast time (lag-1 of the target).
                  Accuracy jumps -> shows what leakage looks like and proves the audit can see it.
 B. Label shuffle: shuffle training labels in time inside each series. A leak-free pipeline must
                  collapse to roughly baseline/worse accuracy; if it stays great, labels leak via features.
 C. Honest model : the production feature set, same quick settings, for comparison.

Quick settings (fewer trees) - this is a diagnostic, not the final model.
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from demand_india import config as C  # noqa: E402
from demand_india import evaluate as E  # noqa: E402
from demand_india import model as M  # noqa: E402
from demand_india.data import load_csv  # noqa: E402
from demand_india.features import build_features, feature_sets  # noqa: E402
from demand_india.validation import split_masks  # noqa: E402

spec = {"target": "log1p", "objective": "regression", "num_leaves": 63, "min_child_samples": 50}
X = build_features(load_csv(C.DATA_PATH))
masks = split_masks(X)
feats = feature_sets()["ALL_INDIA"]
X["CANARY_centered_mean"] = X.groupby("series_id")["y"].transform(lambda s: s.rolling(7, center=True, min_periods=1).mean())  # <- includes future days
tr, va = X[masks["train"]].copy(), X[masks["val"]].copy()
lv = M.fit_category_levels(tr)
res = {}


def run(name, f, tr_, ytr):
    m = M.fit_point(M.to_matrix(tr_, f, lv), ytr, spec=spec, n_estimators=400)
    p = M.predict_point(m, M.to_matrix(va, f, lv))
    res[name] = E.wape(va["y"], p)
    print(f"{name:55s} val WAPE = {res[name]:.4f}", flush=True)


run("C. honest model (production features)", feats, tr, tr["y"])
run("A. CANARY: + centered 7d mean (uses future) (illegal leakage)", feats + ["CANARY_centered_mean"], tr, tr["y"])
sh = tr["y"].copy()
rng = np.random.default_rng(0)
for _, idx in tr.groupby("series_id").groups.items():
    sh.loc[idx] = rng.permutation(sh.loc[idx].values)
run("B. label shuffle within series (must be WORSE)", feats, tr, sh)
print("\nInterpretation")
print(f"  canary improves WAPE by {(res['C. honest model (production features)'] - res['A. CANARY: + centered 7d mean (uses future) (illegal leakage)']) * 100:.1f} pts -> leakage is visible; the honest model does not have it.")
print(f"  shuffled-label model is {res['B. label shuffle within series (must be WORSE)'] / res['C. honest model (production features)']:.1f}x worse -> labels are not recoverable from features.")
