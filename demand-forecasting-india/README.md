# Sales Demand Forecasting for India — Hindu-calendar aware, leakage-safe

Daily demand forecasting for Indian retail (10 cities × 8 categories = 80 series) that knows
about **Diwali, Dhanteras, Raksha Bandhan, Ganesh Chaturthi, Navratri, Eid, Holi, Akshaya Tritiya**
and the **wedding (shubh-vivah) season** — and moves with the lunar calendar instead of assuming
"Diwali = November".

| Held-out TEST (Jul-2025 → Nov-2026, 41k rows) | WAPE ↓ | MAE | Bias |
|---|---|---|---|
| **LightGBM + Indian calendar (this project)** | **18.8 %** | 58.3 | −3.3 % |
| Same model, Gregorian calendar only (ablation) | 22.5 % | 69.6 | −1.9 % |
| Festival-aligned naive (same festival last year, rescaled) | 26.7 % | 82.6 | +0.6 % |
| Moving average (28 d) | 30.7 % | 95.0 | −1.9 % |
| Seasonal naive (t−364) | 33.3 % | 103.1 | −5.9 % |

Around festivals the gap is much larger (Dhanteras: 19.6 % vs 36.2 % without the Indian calendar;
Diwali window: 19.3 % vs 27.7 %). Full tables: `reports/`.

> ⚠️ **Read this first — the data is synthetic.** My environment could not reach Hugging Face, so I
> generated a realistic Indian retail dataset (`src/demand_india/data.py`) with regional festival
> intensity (Durga Puja in the East, Ganesh Chaturthi in the West, Garba/Navratri in Gujarat,
> Karva Chauth in the North…), wedding-muhurat shopping, Pitru-Paksha slowdown, COVID-19 shocks,
> promotions, stock-outs and overdispersed noise. The numbers above prove the *pipeline and the
> value of the calendar features on data with those effects* — **not** accuracy on your real
> business. To get real results, plug in a real dataset (next section) and rerun `scripts/train.py`.
> Also: the generator's demand rules were written by me, so the calendar gain on synthetic data is
> optimistic by construction; expect a smaller (but typically still real) gain on real data.

## Quick start

```bash
pip install -r requirements.txt
python scripts/train.py          # ~4 min on 1 CPU: selection, ablation, test, CV, production model, figures
python scripts/forecast.py       # next 28 days for every store x category -> reports/forecast_next_28d.csv
streamlit run app/dashboard.py   # animated landing page and light/dark forecasting dashboard
pytest -q                        # 24 tests incl. leakage + calendar validation
python scripts/leakage_audit.py  # empirical leakage canary / label-shuffle checks
```

## Using your own / Hugging Face data

Any long-format table with a **date, store, category/item, units sold** works:

```python
from demand_india.data import load_hf, load_csv
df = load_hf("<hf-dataset-name>", split="train",
             mapping={"date": "Date", "store_id": "Store", "category": "Item", "units_sold": "Sales"})
df.to_csv("data/raw/india_retail_sales.csv", index=False)      # then: python scripts/train.py
# or: load_csv("my.csv", mapping={...})
```
Optional columns that become known-in-advance covariates: `promo`, `price`, `list_price`, plus
`city`/`region` (used as categoricals). I did not hard-code a specific Hugging Face dataset because I
could not verify one from here; choose one with daily store-level sales (an Indian one is ideal, any
retail one works since the calendar features are computed from dates). If you change the dataset,
adjust `VAL_START` / `TEST_START` in `src/demand_india/config.py` so validation/test each contain a
Diwali and a wedding season.

## How the Indian calendar is modelled (`calendar_india.py`)

Festival dates come from **astronomy**, not a hard-coded list: PyEphem positions of Sun and Moon give
the daily **tithi** and **paksha**, the **amanta lunar month** (with **Adhik/leap month** detection) and the
**sidereal solar sign** (Lahiri ayanamsa). From these:

* Festival dates by tithi rule (Raksha Bandhan, Ganesh Chaturthi, Navratri, Karva Chauth, Dhanteras,
  Bhai Dooj, Chhath, Akshaya Tritiya, Gudi Padwa/Ugadi, Dev Uthani & Devshayani Ekadashi,
  Sarvapitri Amavasya); Makar Sankranti/Baisakhi from the Sun's ingress. Diwali, Dussehra, Holi,
  Janmashtami and Eid-ul-Fitr come from the `holidays` package.
* **Wedding-season proxy** = *not* Chaturmas (Devshayani→Dev Uthani Ekadashi), *not* Kharmas (Sun in
  Dhanu/Meena) and *not* Adhik-maas — e.g. closed Jul–mid-Nov, Dec 16–Jan 14, Mar 14–Apr 13, and
  Adhik Jyeshtha (17 May–15 Jun 2026).
* Other features: tithi, ekadashi/purnima/amavasya, Pitru Paksha, Navratri, Ramadan, Indian *ritu*,
  salary week, signed day-offset to each of 16 major festivals.
* **Festival-aligned look-back**: "3 days before Diwali-2025" is compared with "3 days before
  Diwali-2024" (not 364 days earlier, which would land on a different point of the festival).
  This is the single most important feature (≈54 % of model gain).

Validation: `tests/test_calendar.py` checks 11 festivals × 5–7 years against published dates (±1 day,
because real observance depends on pradosh/moonrise rules) and the 2018/2020/2023/2026 Adhik months.
Limits: wedding season is a proxy (actual muhurat dates are region-specific); Onam/Pongal-style
regional-calendar festivals and Rakhi-bhadra rules are not modelled — add them in `festival_table()`.

## Why there is no data leakage

Set-up: *direct* forecast, **horizon = 28 days**: at origin T we forecast T+1…T+28.

1. **Every target-derived feature is lagged ≥ 28 days** (`lag_28…364`, rolling stats computed on
   `y.shift(28)`, festival-aligned lags ≥ 300 days). One feature function serves training,
   back-testing and production.
2. **Tested, not just claimed** (`tests/test_leakage.py`): overwrite all targets after a cutoff with
   garbage → features for every date before cutoff+28 are bit-identical. Features also don't change when
   later days are absent from the frame (training vs production parity). This test caught a real bug
   during development (a running counter that depended on the date range passed in).
3. **Chronological splits with a 28-day embargo, asserted in code**: train ≤ 2024-06-02 | val
   2024-07-01…2025-06-30 | test ≥ 2025-07-01 (refit on train+val stops 28 days before test). The first
   365 days only provide lag history. No shuffling anywhere.
4. **Test set touched once.** Model/hyper-parameter selection (6 LightGBM candidates) and early
   stopping use *validation only*. Walk-forward CV folds all lie before the test period.
5. **No global statistics**: no scaling, no target encoding; categorical levels come from the training
   period only (unseen → NaN).
6. **Known-in-advance covariates only**: calendar, planned promo/price, COVID-regime flag. Nothing that
   is only observed after the forecast origin.
7. **Empirical audit** (`scripts/leakage_audit.py`): adding an illegal centered-rolling-mean feature
   lowers validation WAPE (18.9 → 16.8 %), showing what leakage looks like; shuffling training labels
   makes the model 1.8× worse, as it should.

Caveats: model selection saw the validation year, so the two 2024-25 walk-forward folds are not
fully independent of it (the 2 earlier folds and the test period are). The 80 % prediction interval
(quantile models) covers **73.5 %** on test — slightly under-confident; widen it or add conformal
calibration before using it for safety-stock decisions.

## Results by period (TEST WAPE %)

| Period | India calendar | Gregorian only | Seasonal naive |
|---|---|---|---|
| Diwali window (−10…+5 d) | **19.3** | 27.7 | 39.1 |
| Dhanteras (±1 d) | **19.6** | 36.2 | 46.8 |
| Raksha Bandhan | **17.8** | 24.2 | 31.7 |
| Holi | **19.7** | 29.2 | 37.7 |
| Eid-ul-Fitr | **18.7** | 25.3 | 34.1 |
| Wedding season | **18.6** | 20.1 | 29.7 |
| Off-season (Chaturmas/Kharmas/Adhik) | **19.0** | 24.1 | 35.7 |
| Regular days | **19.0** | 21.7 | 30.9 |

Largest gains by category: Jewellery (24.9 vs 35.2), Dry fruits & gifting (19.6 vs 26.9),
Ethnic wear (20.8 vs 28.7), Sweets (19.3 vs 26.5).

## Project layout

```
src/demand_india/  calendar_india.py  Hindu/Indian calendar engine      features.py   leak-free features
                   data.py            synthetic data + CSV/HF loaders   validation.py splits, embargo, CV
                   model.py           LightGBM point + quantile          forecast.py   production inference
                   evaluate.py, plots.py, config.py
scripts/   train.py  forecast.py  leakage_audit.py          app/dashboard.py (Streamlit)
tests/     calendar + leakage + forecast tests               reports/  metrics, tables, figures, predictions
data/raw/india_retail_sales.csv (synthetic)                  artifacts/model.joblib (production model)
```

Figures (`reports/figures/`): festival date drift, forecasts around Diwali/Dhanteras/Durga Puja/wedding
season, error by period, feature importance, wedding-season demand, walk-forward CV.
The app opens on an animated landing page; use **Explore the dashboard** to view forecasts.
Animations respect the device's reduced-motion preference. The dashboard includes a Light/Dark
appearance switch and a festival-card gallery sourced from `app/assets/festivals/`.

## Notes on forecasting a promotion
`forecast()` assumes "no promotion at list price" for future days. Pass `planned=` (columns
`store_id, category, date, promo, price`) to forecast a planned sale.
