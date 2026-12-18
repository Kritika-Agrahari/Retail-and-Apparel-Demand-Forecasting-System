#!/usr/bin/env python
"""Forecast the next N (<=28) days for every store x category from the latest data.

    python scripts/forecast.py --horizon 28 --out reports/forecast_next_28d.csv
"""
import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from demand_india import config as C  # noqa: E402
from demand_india.data import load_csv  # noqa: E402
from demand_india.forecast import forecast  # noqa: E402
from demand_india.model import load_bundle  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(C.DATA_PATH))
ap.add_argument("--model", default=str(C.ARTIFACTS / "model.joblib"))
ap.add_argument("--horizon", type=int, default=C.HORIZON)
ap.add_argument("--out", default=str(C.REPORTS / "forecast_next_28d.csv"))
a = ap.parse_args()

hist = load_csv(a.data)
fc = forecast(hist, load_bundle(a.model), a.horizon)
fc.to_csv(a.out, index=False)
print(f"history ends {hist.date.max().date()} -> forecast {fc.date.min().date()} .. {fc.date.max().date()}  ({len(fc)} rows) -> {a.out}")
print(fc.groupby("category")[["forecast"]].sum().round(0).rename(columns={"forecast": "total units, all cities"}))
