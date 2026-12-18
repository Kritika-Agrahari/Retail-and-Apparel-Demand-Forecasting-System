#!/usr/bin/env python
"""
End-to-end, leakage-safe training pipeline.

  1. load data -> leak-free features (all target features shifted >= 28 days)
  2. chronological split: train | val | test with a 28-day embargo
  3. model selection on VALIDATION only (6 LightGBM candidates)
  4. ablation: same model with Gregorian-only calendar vs full Indian calendar
  5. refit on train+val (embargoed), score on TEST exactly once, with baselines
  6. 80% prediction intervals (quantile models) + coverage
  7. walk-forward CV (4 expanding folds) for stability
  8. production model refit on all data -> artifacts/model.joblib
  9. figures + metrics.json

Run:  python scripts/train.py            (about 10-15 min on 1 CPU)
"""
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from demand_india import config as C  # noqa: E402
from demand_india import evaluate as E  # noqa: E402
from demand_india import model as M  # noqa: E402
from demand_india import plots  # noqa: E402
from demand_india.data import generate_synthetic, load_csv  # noqa: E402
from demand_india.features import build_features, feature_sets  # noqa: E402
from demand_india.validation import split_masks, walk_forward_folds  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def main():
    C.ARTIFACTS.mkdir(exist_ok=True, parents=True)
    C.FIGURES.mkdir(exist_ok=True, parents=True)
    if not C.DATA_PATH.exists():
        log("data missing -> generating synthetic dataset")
        C.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_synthetic().to_csv(C.DATA_PATH, index=False)
    raw = load_csv(C.DATA_PATH)  # validates the standard schema (works for your own CSV too)
    X = build_features(raw)
    fs = feature_sets()
    F_IN, F_GR = fs["ALL_INDIA"], fs["ALL_GREGORIAN_ONLY"]
    masks = split_masks(X)
    log("rows", len(X), "| series", X.series_id.nunique(), "|", {k: int(v.sum()) for k, v in masks.items()})

    # ------------------------------------------------------------------ 3. model selection (val only)
    levels = M.fit_category_levels(X[masks["train"]])
    Xtr, ytr = X[masks["train"]], X.loc[masks["train"], "y"]
    Xva, yva = X[masks["val"]], X.loc[masks["val"], "y"]
    Mtr, Mva = M.to_matrix(Xtr, F_IN, levels), M.to_matrix(Xva, F_IN, levels)
    sel = []
    best = None
    for name, spec in C.CANDIDATES.items():
        m = M.fit_point(Mtr, ytr, Mva, yva, spec)
        w = E.wape(yva, M.predict_point(m, Mva))
        sel.append({"candidate": name, "val_WAPE": w, "best_iter": M.best_iters(m)})
        log(f"candidate {name:12s} val WAPE {w:.4f} (iters {M.best_iters(m)})")
        if best is None or w < best[1]:
            best = (name, w, m)
    best_name, best_val, best_model = best
    spec = C.CANDIDATES[best_name]
    n_iter = M.best_iters(best_model)
    pd.DataFrame(sel).to_csv(C.REPORTS / "model_selection_val.csv", index=False)
    log("selected", best_name, "val WAPE", round(best_val, 4))

    # ------------------------------------------------------------------ 4. ablation on val (Gregorian only)
    Mtr_g, Mva_g = M.to_matrix(Xtr, F_GR, levels), M.to_matrix(Xva, F_GR, levels)
    m_g = M.fit_point(Mtr_g, ytr, Mva_g, yva, spec)
    val_greg = E.wape(yva, M.predict_point(m_g, Mva_g))
    n_iter_g = M.best_iters(m_g)
    log(f"val WAPE  India-calendar {best_val:.4f}  vs Gregorian-only {val_greg:.4f}")

    # ------------------------------------------------------------------ quantile models (early stop on val)
    q = {a: M.fit_quantile(Mtr, ytr, a, Mva, yva, spec) for a in (0.1, 0.9)}
    n_iter_q = {a: M.best_iters(m) for a, m in q.items()}
    log("quantile iters", n_iter_q)

    # ------------------------------------------------------------------ 5. refit on train+val, TEST once
    Xrf, yrf = X[masks["refit"]], X.loc[masks["refit"], "y"]
    levels_rf = M.fit_category_levels(Xrf)
    Xte = X[masks["test"]].copy()
    yte = Xte["y"]
    scale = 1.1  # slightly more data -> slightly more trees
    Mrf, Mte = M.to_matrix(Xrf, F_IN, levels_rf), M.to_matrix(Xte, F_IN, levels_rf)
    m_in = M.fit_point(Mrf, yrf, spec=spec, n_estimators=int(n_iter * scale))
    Xte["pred_india"] = M.predict_point(m_in, Mte)
    Mrf_g, Mte_g = M.to_matrix(Xrf, F_GR, levels_rf), M.to_matrix(Xte, F_GR, levels_rf)
    m_gr = M.fit_point(Mrf_g, yrf, spec=spec, n_estimators=int(n_iter_g * scale))
    Xte["pred_gregorian"] = M.predict_point(m_gr, Mte_g)
    # baselines (all use information available >= 28 days before the target day)
    Xte["pred_seasonal_naive"] = Xte["lag_364"].fillna(Xte["roll_mean_28"])
    Xte["pred_festival_aligned"] = Xte["lag_fest_aligned_scaled"].fillna(Xte["roll_mean_28"])
    Xte["pred_moving_avg_28"] = Xte["roll_mean_28"]
    for a in (0.1, 0.9):
        mq = M.fit_quantile(Mrf, yrf, a, spec=spec, n_estimators=int(n_iter_q[a] * scale))
        Xte[f"p{int(a * 100)}"] = np.maximum(M.predict_point(mq, Mte), 0)
    Xte["p10"], Xte["p90"] = np.minimum(Xte.p10, Xte.pred_india), np.maximum(Xte.p90, Xte.pred_india)
    pred_cols = ["pred_india", "pred_gregorian", "pred_festival_aligned", "pred_seasonal_naive", "pred_moving_avg_28"]
    test_tbl = pd.DataFrame({c: E.summary(yte, Xte[c]) for c in pred_cols}).T
    cover = E.interval_report(yte, Xte.p10, Xte.p90, 0.8)
    log("TEST metrics\n" + test_tbl.round(4).to_string())
    log("TEST 80% interval:", {k: round(v, 3) for k, v in cover.items()})

    # slices
    sl = E.festival_slices(Xte)
    slice_rows = []
    for nm, mk in sl.items():
        g = Xte[mk.values]
        if len(g) > 50:
            slice_rows.append({"slice": nm, "n": len(g), **{c.replace("pred_", ""): E.wape(g.y, g[c]) for c in pred_cols}})
    slices = pd.DataFrame(slice_rows)
    by_cat = E.by_group(Xte, "category", pred_cols)
    by_city = E.by_group(Xte, "city", pred_cols)
    slices.round(4).to_csv(C.REPORTS / "test_wape_by_slice.csv", index=False)
    by_cat.round(4).to_csv(C.REPORTS / "test_wape_by_category.csv", index=False)
    by_city.round(4).to_csv(C.REPORTS / "test_wape_by_city.csv", index=False)
    test_tbl.round(5).to_csv(C.REPORTS / "test_metrics.csv")
    keep = ["date", "series_id", "city", "category", "y"] + pred_cols + ["p10", "p90", "fest_offset_nearest"]
    Xte[keep].round(2).to_csv(C.REPORTS / "test_predictions.csv.gz", index=False)

    # ------------------------------------------------------------------ 7. walk-forward CV
    cv_rows = []
    for name, tr, te in walk_forward_folds(X):
        lv = M.fit_category_levels(X[tr])
        row = {"fold": name}
        for tag, feats, n in (("india", F_IN, n_iter), ("gregorian", F_GR, n_iter_g)):
            n_fit = int(min(n, 700))
            mm = M.fit_point(M.to_matrix(X[tr], feats, lv), X.loc[tr, "y"], spec=spec, n_estimators=n_fit)
            row[f"WAPE_{tag}"] = E.wape(X.loc[te, "y"], M.predict_point(mm, M.to_matrix(X[te], feats, lv)))
        fold_te = X[te]
        row["WAPE_seasonal_naive"] = E.wape(fold_te.y, fold_te.lag_364.fillna(fold_te.roll_mean_28))
        cv_rows.append(row)
        log("CV fold", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    cv = pd.DataFrame(cv_rows)
    cv.round(4).to_csv(C.REPORTS / "walk_forward_cv.csv", index=False)

    # ------------------------------------------------------------------ 8. production model (all data)
    Xfu, yfu = X[masks["full"]], X.loc[masks["full"], "y"]
    levels_fu = M.fit_category_levels(Xfu)
    Mfu = M.to_matrix(Xfu, F_IN, levels_fu)
    prod = M.fit_point(Mfu, yfu, spec=spec, n_estimators=int(n_iter * 1.15))
    prod_q = {a: M.fit_quantile(Mfu, yfu, a, spec=spec, n_estimators=int(n_iter_q[a] * 1.15)) for a in (0.1, 0.9)}
    imp = M.feature_importance(prod, F_IN)
    imp.to_csv(C.REPORTS / "feature_importance.csv", index=False)
    M.save_bundle(C.ARTIFACTS / "model.joblib", point=prod, q10=prod_q[0.1], q90=prod_q[0.9], features=F_IN,
                  cat_levels=levels_fu, horizon=C.HORIZON, spec_name=best_name,
                  trained_through=str(Xfu.date.max().date()))
    log("saved artifacts/model.joblib")

    # ------------------------------------------------------------------ 9. report
    metrics = {
        "selected_model": best_name, "val_WAPE_india": best_val, "val_WAPE_gregorian_only": val_greg,
        "test": test_tbl.round(5).to_dict("index"), "test_interval_80": cover,
        "walk_forward_cv_mean": cv.drop(columns="fold").mean().round(5).to_dict(),
        "splits": {"val_start": C.VAL_START, "test_start": C.TEST_START, "embargo_days": C.EMBARGO_DAYS,
                   "horizon": C.HORIZON, "warmup_days": C.WARMUP_DAYS},
        "n_features": {"india": len(F_IN), "gregorian_only": len(F_GR)},
        "train_rows": int(masks["train"].sum()), "test_rows": int(masks["test"].sum()),
    }
    (C.REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plots.make_all(Xte, imp, slices, cv, C.FIGURES)
    log("done. test WAPE india %.4f | gregorian-only %.4f | seasonal-naive %.4f" % (
        test_tbl.loc["pred_india", "WAPE"], test_tbl.loc["pred_gregorian", "WAPE"],
        test_tbl.loc["pred_seasonal_naive", "WAPE"]))


if __name__ == "__main__":
    main()
