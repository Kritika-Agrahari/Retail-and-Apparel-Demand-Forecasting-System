# Retail & Apparel Demand Forecasting System

**A leakage-safe, Hindu-calendar-aware 28-day retail & apparel demand forecasting system for India**, combining an astronomical lunar calendar engine (`PyEphem`), LightGBM point + quantile forecasting, a Streamlit interactive dashboard, and a React + Tailwind CSS showcase web app.

> **Note on data:** Because external dataset downloads were unavailable during development, the bundled dataset (`demand-forecasting-india/data/raw/india_retail_sales.csv`) is synthetically generated across **10 Indian cities × 8 retail & apparel categories (80 daily time series)** with behavioural festival, wedding-season, promotion, and regional demand rules. You can plug in any real store-category daily sales CSV or Hugging Face dataset via `load_csv()` / `load_hf()`.

---

## Why Standard Forecasting Fails in Indian Retail

In India, major retail peaks follow **lunisolar calendars**, shifting by 10–20 days every Gregorian year (e.g., Diwali moved from **Nov 14, 2020** to **Nov 4, 2021**, **Oct 24, 2022**, **Nov 12, 2023**, **Oct 31, 2024**, and **Oct 20, 2025**). A standard 364-day seasonal lag (`t − 364`) or Gregorian month/week feature compares a peak festival day against a normal day in the previous year.

This system models the Indian calendar directly from **astronomy**, aligns historical look-backs to the **same relative festival offset** (e.g., *3 days before Diwali-2025* vs. *3 days before Diwali-2024*), and enforces strict **28-day embargo and lag guarantees** verified by automated leakage tests.

---

## Key Results (Held-Out Test Set: Jul 2025 – Nov 2026, 41,280 rows)

| Model / Baseline | WAPE ↓ | MAE ↓ | RMSE ↓ | Bias |
|---|---:|---:|---:|---:|
| **LightGBM (Poisson) + Indian Calendar (76 features)** | **18.84%** | **58.34** | **109.51** | −3.28% |
| LightGBM — Gregorian Calendar Only (ablation, 37 features) | 22.47% | 69.58 | 127.50 | −1.86% |
| Festival-Aligned Naive (rescaled same festival last year) | 26.68% | 82.60 | 143.63 | +0.59% |
| Moving Average (28-day) | 30.68% | 95.01 | 163.55 | −1.90% |
| Seasonal Naive (`t − 364`) | 33.28% | 103.06 | 184.24 | −5.85% |

- **Walk-Forward Cross-Validation (4 chronological folds):** Mean WAPE **19.39%** (Indian calendar) vs. **21.99%** (Gregorian-only) vs. **31.54%** (Seasonal naive).
- **80% Prediction Interval (Quantile LightGBM):** 73.5% empirical coverage on the held-out test set (mean width: 165.3 units).
- **Festival & Category Impact (Test WAPE):**
  - **Dhanteras (`±1 d`):** **19.59%** vs. 36.15% (Gregorian-only)
  - **Diwali Window (`−10…+5 d`):** **19.29%** vs. 27.70% (Gregorian-only)
  - **Holi (`−6…+1 d`):** **19.66%** vs. 29.16% (Gregorian-only)
  - **Jewellery:** **24.90%** vs. 35.15% | **Ethnic Wear:** **20.84%** vs. 28.70% | **Dry Fruits & Gifting:** **19.59%** vs. 26.94%

![Festival Forecast Comparison](demand-forecasting-india/reports/figures/02_festival_forecasts_test.png)
![WAPE by Period](demand-forecasting-india/reports/figures/03_wape_by_period.png)

---

## Core Engineering Highlights

### 1. Astronomical Indian Calendar Engine (`calendar_india.py`)
- Uses **PyEphem** Sun/Moon longitudes to compute daily **tithi**, **paksha**, **amanta lunar months**, **Adhik-maas (leap month)** detection, and **sidereal solar ingress** (Lahiri ayanamsa).
- Derives dates for 16+ major Indian festivals (Diwali, Dhanteras, Raksha Bandhan, Ganesh Chaturthi, Navratri, Dussehra, Karva Chauth, Bhai Dooj, Chhath, Akshaya Tritiya, Holi, Janmashtami, Eid-ul-Fitr, Makar Sankranti, etc.) and validates them against published calendars across 2016–2030.
- Models the **wedding season (shubh-vivah)** proxy by closing windows during *Chaturmas*, *Kharmas*, and *Adhik-maas*, alongside *Pitru Paksha*, *Ramadan*, Indian *ritu*, and salary-week signals.
- Computes **festival-aligned look-backs** (`lag_fest_aligned`), which contribute **~54.1%** of total model gain (`feature_importance.csv`).

### 2. Zero-Leakage Direct 28-Day Forecasting Pipeline
- **Direct 28-day horizon:** All target-derived lags (`lag_28…364`), rolling windows (`y.shift(28)`), and festival-aligned lags (`≥ 300 days`) strictly respect the 28-day forecast horizon.
- **Chronological splits with 28-day embargo:**
  - Warmup: first 365 days (lag history only)
  - Train: up to `2024-06-02` (158,400 rows) | Validation: `2024-07-01` – `2025-06-30` | Test: `2025-07-01` onward (41,280 rows, evaluated once)
- **Automated Leakage Verification (`tests/` & `scripts/leakage_audit.py`):**
  - **24 passing pytest tests** verifying astronomical dates, horizon bounds, train/prod feature parity, and target-perturbation invariance (corrupting future targets leaves all features prior to `cutoff + 28` bit-identical).
  - Empirical audit confirms label shuffling degrades performance (~1.8× worse) and illegal centered features expose artificial leakage gains.

### 3. Interactive Dashboard & Web Showcase
- **Streamlit App (`demand-forecasting-india/app/dashboard.py`):** Light/Dark theme toggle, 28-day store × category forecast explorer with 80% quantile intervals, festival calendar gallery, and promotional scenario support.
- **React Landing Page (`india-forecast-landing/`):** Built with React 19, TypeScript, Vite, Tailwind CSS v4, and Framer Motion to present the model benchmarks, architecture, and evaluation figures.

---

## Repository Structure

```text
.
├── demand-forecasting-india/
│   ├── app/
│   │   ├── dashboard.py              # Streamlit forecasting dashboard (Light/Dark + festival gallery)
│   │   └── assets/festivals/         # Festival & season imagery
│   ├── artifacts/
│   │   └── model.joblib              # Trained LightGBM point + quantile model bundle
│   ├── data/raw/
│   │   └── india_retail_sales.csv    # Synthetic 10-city × 8-category daily sales panel
│   ├── reports/
│   │   ├── figures/                  # Generated evaluation & EDA plots (01–06)
│   │   ├── metrics.json              # Validation, test, and walk-forward CV summary
│   │   └── *.csv                     # Slice, category, city, and 28-day forecast outputs
│   ├── scripts/
│   │   ├── train.py                  # Full pipeline: candidate selection, ablation, CV, refit, plots
│   │   ├── forecast.py               # Generate next 28-day forecasts -> reports/forecast_next_28d.csv
│   │   └── leakage_audit.py          # Canary leakage & label-shuffle audit
│   ├── src/demand_india/
│   │   ├── calendar_india.py         # PyEphem Hindu/lunar calendar & festival-offset engine
│   │   ├── features.py               # 76 leak-free India features + 37 Gregorian ablation features
│   │   ├── model.py                  # LightGBM point + 10%/90% quantile bundle
│   │   ├── validation.py             # Chronological splits, 28-day embargo, walk-forward CV
│   │   ├── forecast.py, evaluate.py, plots.py, data.py, config.py
│   ├── tests/                        # 24 unit, calendar, forecast, and leakage tests
│   ├── pyproject.toml
│   └── requirements.txt
├── india-forecast-landing/           # React + TypeScript + Vite + Tailwind CSS landing page
└── indian-festivals-and-seasons/     # Festival visual assets (+ archive)
```

---

## Quick Start

### 1. Python ML Pipeline & Streamlit Dashboard

```bash
cd demand-forecasting-india
pip install -r requirements.txt

# Run tests (calendar validation, forecast smoke tests, and leakage invariants)
pytest -q

# Train & evaluate (candidate selection, Gregorian ablation, walk-forward CV, figures)
python scripts/train.py

# Generate 28-day forecasts for all 80 store × category series
python scripts/forecast.py

# Run empirical leakage audit
python scripts/leakage_audit.py

# Launch the Streamlit dashboard
streamlit run app/dashboard.py
```

### 2. React Landing Page (`india-forecast-landing/`)

```bash
cd india-forecast-landing
npm install
npm run dev
```

---

## Tech Stack

- **ML & Data:** Python, LightGBM (Poisson & Quantile objectives), Pandas, NumPy, Joblib, Matplotlib, Plotly
- **Astronomical Calendar:** PyEphem (`ephem`), `holidays`
- **Testing & Quality:** Pytest (leakage invariance, split embargo, astronomical calendar checks)
- **Applications:** Streamlit (interactive dashboard), React 19, TypeScript, Vite, Tailwind CSS, Framer Motion
