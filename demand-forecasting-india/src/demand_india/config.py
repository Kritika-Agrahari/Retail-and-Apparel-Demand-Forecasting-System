"""Central configuration (all dates are inclusive unless stated)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "india_retail_sales.csv"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

HORIZON = 28                  # forecast up to 28 days ahead (direct strategy)
WARMUP_DAYS = 365             # first year only supplies history for lags (never trained on)
EMBARGO_DAYS = HORIZON        # gap between the last fitted day and the first evaluated day
VAL_START = "2024-07-01"      # validation: Jul-2024 .. Jun-2025 (contains Diwali-2024 + wedding season)
TEST_START = "2025-07-01"     # test: Jul-2025 .. end (Diwali-2025, Diwali-2026, 2 wedding seasons, Holi-2026)
SEED = 42

# Candidate hyper-parameter sets - chosen ONLY on the validation period.
CANDIDATES = {
    "log_l2_63": dict(target="log1p", objective="regression", num_leaves=63, min_child_samples=50),
    "log_l2_127": dict(target="log1p", objective="regression", num_leaves=127, min_child_samples=30),
    "log_l1_63": dict(target="log1p", objective="regression_l1", num_leaves=63, min_child_samples=50),
    "tweedie_63": dict(target="none", objective="tweedie", tweedie_variance_power=1.3, num_leaves=63, min_child_samples=50),
    "tweedie_127": dict(target="none", objective="tweedie", tweedie_variance_power=1.3, num_leaves=127, min_child_samples=30),
    "poisson_63": dict(target="none", objective="poisson", num_leaves=63, min_child_samples=50),
}
COMMON_PARAMS = dict(learning_rate=0.1, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                     reg_lambda=1.0, n_estimators=4000, random_state=SEED, n_jobs=-1, verbose=-1)
EARLY_STOP = 80
