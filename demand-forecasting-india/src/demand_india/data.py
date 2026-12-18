"""
Data layer.

1. `generate_synthetic()` - realistic daily Indian retail panel (10 cities x 8 categories).
   The demand process is built from *behavioural* rules (regional festival intensity,
   wedding-muhurat shopping, Pitru-Paksha slowdown, COVID shocks, promotions, noise) and
   is deliberately not a copy of the model features.
2. `load_csv()` / `load_hf()` - plug in ANY real dataset by mapping its columns to the
   standard schema below (see README, "Using your own / Hugging Face data").

Standard schema (long format, one row per store x category x day):
    date, store_id, city, region, category, units_sold,
    [optional known-in-advance covariates] promo, price, list_price
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import calendar_india as ci

REQUIRED_COLS = ["date", "store_id", "category", "units_sold"]
OPTIONAL_COLS = ["city", "region", "promo", "price", "list_price"]

# ----------------------------------------------------------------------------------
# Synthetic generator
# ----------------------------------------------------------------------------------
CITIES = {  # city: (region, size factor)
    "Delhi": ("North", 1.60), "Mumbai": ("West", 1.55), "Bengaluru": ("South", 1.35),
    "Kolkata": ("East", 1.10), "Chennai": ("South", 1.10), "Hyderabad": ("South", 1.15),
    "Lucknow": ("North", 0.80), "Jaipur": ("North", 0.85), "Pune": ("West", 0.95),
    "Ahmedabad": ("West", 0.90),
}
# category: (base units/day, list price INR, weekend lift, promo elasticity)
CATEGORIES = {
    "Sweets & Snacks": (120, 450, 0.10, 0.6), "Ethnic Wear": (60, 1800, 0.18, 2.0),
    "Jewellery": (12, 25000, 0.15, 0.8), "Electronics": (25, 9000, 0.15, 2.5),
    "Grocery Staples": (400, 120, 0.08, 0.8), "Home Decor": (30, 650, 0.15, 1.6),
    "Dry Fruits & Gifting": (45, 900, 0.10, 1.0), "Beverages": (150, 60, 0.12, 1.0),
}
CAT_ORDER = list(CATEGORIES)

# festival: (days of build-up tau_pre, days of tail tau_post, {category: peak uplift})
FESTIVAL_EFFECT = {
    "diwali": (7, 2.0, {"Sweets & Snacks": 2.5, "Ethnic Wear": 1.8, "Jewellery": 0.8, "Electronics": 1.2,
                        "Grocery Staples": 0.7, "Home Decor": 2.2, "Dry Fruits & Gifting": 2.8, "Beverages": 0.3}),
    "dhanteras": (2, 0.6, {"Jewellery": 3.5, "Electronics": 1.5, "Home Decor": 1.0, "Sweets & Snacks": 0.5}),
    "bhai_dooj": (2, 1.0, {"Sweets & Snacks": 0.8, "Dry Fruits & Gifting": 0.8, "Ethnic Wear": 0.3}),
    "raksha_bandhan": (5, 1.0, {"Sweets & Snacks": 2.0, "Dry Fruits & Gifting": 1.5, "Ethnic Wear": 0.5, "Jewellery": 0.2}),
    "holi": (6, 1.0, {"Sweets & Snacks": 1.2, "Beverages": 1.0, "Grocery Staples": 0.4, "Ethnic Wear": 0.5,
                      "Dry Fruits & Gifting": 0.6}),
    "ganesh_chaturthi": (5, 4.0, {"Sweets & Snacks": 1.6, "Home Decor": 0.8, "Dry Fruits & Gifting": 0.5}),
    "navratri_start": (2, 8.0, {"Ethnic Wear": 0.9, "Sweets & Snacks": 0.4, "Grocery Staples": 0.5}),
    "dussehra": (3, 3.0, {"Jewellery": 0.7, "Electronics": 0.5, "Sweets & Snacks": 0.9, "Ethnic Wear": 0.5}),
    "karva_chauth": (3, 0.5, {"Jewellery": 0.6, "Ethnic Wear": 0.8, "Sweets & Snacks": 0.5, "Home Decor": 0.2}),
    "eid_ul_fitr": (7, 1.0, {"Ethnic Wear": 1.2, "Sweets & Snacks": 1.5, "Dry Fruits & Gifting": 1.5, "Grocery Staples": 0.5}),
    "akshaya_tritiya": (2, 0.3, {"Jewellery": 3.0}),
    "makar_sankranti": (3, 1.0, {"Sweets & Snacks": 1.8, "Dry Fruits & Gifting": 1.0}),
    "janmashtami": (3, 0.5, {"Sweets & Snacks": 0.8, "Dry Fruits & Gifting": 0.3}),
    "christmas": (5, 3.0, {"Sweets & Snacks": 0.5, "Dry Fruits & Gifting": 0.8, "Beverages": 0.4}),
    "new_year_eve": (2, 0.5, {"Beverages": 0.5, "Sweets & Snacks": 0.3}),
}
# regional intensity multipliers (default 1.0)
REGION_MULT = {
    "diwali": {"North": 1.25, "West": 1.20, "South": 0.90, "East": 0.80},
    "ganesh_chaturthi": {"West": 1.8, "South": 0.8, "North": 0.4, "East": 0.3},
    "navratri_start": {"West": 1.8, "North": 1.3, "East": 0.7, "South": 0.6},
    "holi": {"North": 1.4, "West": 1.0, "East": 1.0, "South": 0.4},
    "makar_sankranti": {"South": 1.6, "West": 1.5, "North": 1.2, "East": 1.0},
    "raksha_bandhan": {"North": 1.4, "West": 1.2, "South": 0.4, "East": 0.6},
    "dussehra": {"East": 2.2, "North": 1.2, "West": 1.0, "South": 0.8},   # Durga Puja in the East
    "karva_chauth": {"North": 1.8, "West": 0.9, "East": 0.3, "South": 0.2},
    "christmas": {"South": 1.3, "East": 1.3, "North": 0.9, "West": 1.0},
}
EID_CITY = {"Hyderabad": 1.8, "Lucknow": 1.7, "Kolkata": 1.2, "Delhi": 1.2, "Mumbai": 1.2}
WEDDING_AMP = {"Ethnic Wear": 0.7, "Jewellery": 0.9, "Home Decor": 0.25, "Sweets & Snacks": 0.3,
               "Dry Fruits & Gifting": 0.35, "Electronics": 0.15, "Grocery Staples": 0.10, "Beverages": 0.05}
WEDDING_REGION = {"North": 1.25, "West": 1.0, "South": 1.0, "East": 0.9}
# Rikta tithis (4, 9, 14) and Amavasya are avoided for marriages; these draw most shopping
AUSPICIOUS_TITHIS = {2, 3, 5, 7, 10, 11, 12, 13, 17, 18, 20, 22, 25, 26, 27, 28}


def _festival_uplift(dates, ft, region, city, cat) -> np.ndarray:
    """Sum of festival-shaped uplifts for one series (vector over dates)."""
    d = dates.values.astype("datetime64[D]")
    up = np.zeros(len(d))
    for f, (tau_pre, tau_post, amps) in FESTIVAL_EFFECT.items():
        if cat not in amps:
            continue
        amp = amps[cat] * REGION_MULT.get(f, {}).get(region, 1.0)
        if f == "eid_ul_fitr":
            amp *= EID_CITY.get(city, 0.8)
        for F in ft.loc[ft.festival == f, "date"].values.astype("datetime64[D]"):
            k = (d - F).astype(int)
            near = np.abs(k) < 40
            if not near.any():
                continue
            kk = k[near].astype(float)
            shape = np.where(kk <= 0, np.exp(kk / tau_pre), np.exp(-kk / max(tau_post, 0.3)))
            up[near] += amp * shape
    return up


def _covid_factor(dates, cat) -> tuple[np.ndarray, np.ndarray]:
    """(demand multiplier, wedding multiplier): 2020 lockdown, unlock, 2021 wave-2, recovery."""
    d = dates.values.astype("datetime64[D]")
    mult, wed = np.ones(len(d)), np.ones(len(d))
    essential = cat == "Grocery Staples"
    low = {"Ethnic Wear": .15, "Jewellery": .08, "Electronics": .15, "Home Decor": .2, "Sweets & Snacks": .30,
           "Dry Fruits & Gifting": .45, "Beverages": .30, "Grocery Staples": 1.05}[cat]

    def ramp(a, b, lo, hi):
        m = (d >= np.datetime64(a)) & (d <= np.datetime64(b))
        if m.any():
            mult[m] = np.linspace(lo, hi, int(m.sum()))

    ramp("2020-03-25", "2020-05-31", low, low)
    ramp("2020-06-01", "2020-09-30", low, 0.95 if essential else 0.90)
    ramp("2020-10-01", "2021-03-31", 0.92, 1.0)
    ramp("2021-04-10", "2021-06-15", 1.0 if essential else 0.65, 1.0 if essential else 0.55)
    ramp("2021-06-16", "2021-09-15", 0.8, 0.98)
    wed[(d >= np.datetime64("2020-03-25")) & (d <= np.datetime64("2021-03-31"))] = 0.35
    wed[(d >= np.datetime64("2021-04-10")) & (d <= np.datetime64("2021-12-31"))] = 0.5
    return mult, wed


def generate_synthetic(start="2018-01-01", end="2026-11-28", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    cal = ci.calendar_frame(dates)
    ft = ci.festival_table(2016, 2030)
    years = (dates - dates[0]).days.values / 365.25

    # wedding shopping intensity: season flag x auspicious-tithi pull, smoothed (people shop ahead)
    pull = 1.0 + 0.6 * cal.tithi.isin(AUSPICIOUS_TITHIS).astype(float)
    wed_core = cal.is_wedding_season.values * pull.values
    wed_core = pd.Series(wed_core).rolling(7, center=True, min_periods=1).mean().values
    # extra pull in the classic peak windows
    wed_peak = 1.0 + 0.5 * (cal.is_wedding_season.values * (
        ((cal.doy >= 325) & (cal.doy <= 345)) | ((cal.doy >= 40) & (cal.doy <= 60)) |
        ((cal.doy >= 118) & (cal.doy <= 150)))).astype(float)
    wed_signal = wed_core * wed_peak

    # promotion calendar prob (big festival sale seasons + end-of-season sale months)
    sale_season = (np.abs(cal["off_diwali"].fillna(99)) <= 21) | cal.month.isin([1, 7]) | (cal["off_holi"].abs() <= 7)
    p_promo_start = np.where(sale_season, 0.10, 0.025)

    rows = []
    store_ids = {c: f"S{i + 1:02d}" for i, c in enumerate(CITIES)}
    for city, (region, size) in CITIES.items():
        wk = pd.Series(rng.normal(0, 1, len(dates) // 7 + 2)).ewm(alpha=0.2).mean().values  # AR-like weekly shocks
        store_shock = np.repeat(wk, 7)[: len(dates)] * 0.06
        store_trend = rng.uniform(0.05, 0.11)
        for cat in CAT_ORDER:
            base, list_p, wk_lift, elast = CATEGORIES[cat]
            lvl = base * size * rng.uniform(0.85, 1.15)
            trend = (1 + store_trend) ** years
            weekday = 1 + wk_lift * np.isin(cal.dow.values, [5, 6]) - 0.04 * np.isin(cal.dow.values, [0, 1])
            salary = 1 + 0.08 * cal.is_salary_week.values * (1.3 if cat in ("Electronics", "Ethnic Wear", "Jewellery") else 0.6)
            # seasonal base
            season = np.ones(len(dates))
            if cat == "Beverages":
                season += 0.6 * np.exp(-0.5 * ((cal.doy.values - 135) / 35.0) ** 2)
            if cat == "Dry Fruits & Gifting":
                season += 0.35 * np.exp(-0.5 * ((((cal.doy.values - 355 + 183) % 366) - 183) / 45.0) ** 2)
            if cat == "Electronics":
                season += 0.10 * np.exp(-0.5 * ((cal.doy.values - 125) / 25.0) ** 2)  # summer ACs
            fest = 1 + _festival_uplift(dates, ft, region, city, cat)
            wed = 1 + WEDDING_AMP[cat] * WEDDING_REGION[region] * wed_signal
            c_mult, c_wed = _covid_factor(dates, cat)
            wed = 1 + (wed - 1) * c_wed
            fest = 1 + (fest - 1) * np.where(c_mult < 0.5, 0.2, np.where(c_mult < 0.95, 0.6, 1.0))
            pitru = np.where(cal.is_pitru_paksha.values == 1, 0.88 if cat in ("Jewellery", "Electronics", "Home Decor", "Ethnic Wear") else 1.0, 1.0)
            adhik = np.where(cal.is_adhik_maas.values == 1, 0.93 if cat in ("Jewellery", "Ethnic Wear", "Home Decor") else 1.0, 1.0)

            # promotions: blocks of 3-7 days
            promo, disc = np.zeros(len(dates), int), np.zeros(len(dates))
            for i in np.where(rng.random(len(dates)) < p_promo_start)[0]:
                n = rng.integers(3, 8)
                promo[i: i + n] = 1
                disc[i: i + n] = rng.uniform(0.10, 0.35)
            promo_lift = np.exp(elast * disc)

            mu = (lvl * trend * weekday * salary * season * fest * wed * c_mult * pitru * adhik
                  * promo_lift * np.exp(store_shock))
            lam = mu * rng.gamma(shape=25, scale=1 / 25, size=len(dates))      # overdispersion
            stock = rng.random(len(dates)) < 0.006                               # stock-outs
            lam = np.where(stock, lam * 0.25, lam)
            units = rng.poisson(lam)
            infl = 1.05 ** years * rng.uniform(0.97, 1.03)
            lp = list_p * infl * {"Delhi": 1.04, "Mumbai": 1.08}.get(city, 1.0)
            rows.append(pd.DataFrame({
                "date": dates, "store_id": store_ids[city], "city": city, "region": region,
                "category": cat, "units_sold": units.astype(int), "promo": promo,
                "list_price": np.round(lp, 2), "price": np.round(lp * (1 - disc), 2)}))
    df = pd.concat(rows, ignore_index=True)
    return df.sort_values(["store_id", "category", "date"]).reset_index(drop=True)


# ----------------------------------------------------------------------------------
# Loading real data (CSV / Hugging Face) -> standard schema
# ----------------------------------------------------------------------------------
def standardize(df: pd.DataFrame, mapping: dict | None = None, freq: str = "D") -> pd.DataFrame:
    """
    Rename columns via `mapping` (standard_name -> your_column), validate, aggregate to daily,
    and add `series_id`. Missing dates inside a series are NOT zero-filled silently: they are
    kept as NaN so that you decide (zero-fill only if the item truly had no sales).
    """
    df = df.rename(columns={v: k for k, v in (mapping or {}).items()}).copy()
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing}. Provide a mapping, see README.")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["store_id"], df["category"] = df["store_id"].astype(str), df["category"].astype(str)
    for c, default in [("city", None), ("region", None)]:
        if c not in df.columns:
            df[c] = df["store_id"] if c == "city" else "NA"
    agg = {"units_sold": "sum"}
    for c in ("promo", "price", "list_price"):
        if c in df.columns:
            agg[c] = "max" if c == "promo" else "mean"
    keys = ["store_id", "city", "region", "category", "date"]
    df = df.groupby(keys, as_index=False).agg(agg)
    if (df.units_sold < 0).any():
        raise ValueError("Negative units_sold found - clean returns before forecasting.")
    return df.sort_values(["store_id", "category", "date"]).reset_index(drop=True)


def load_csv(path: str, mapping: dict | None = None) -> pd.DataFrame:
    return standardize(pd.read_csv(path), mapping)


def load_hf(name: str, split: str = "train", mapping: dict | None = None, config: str | None = None) -> pd.DataFrame:
    """Load a Hugging Face dataset (needs `pip install datasets` and internet) and standardize it."""
    from datasets import load_dataset  # local import: optional dependency
    ds = load_dataset(name, config, split=split)
    return standardize(ds.to_pandas(), mapping)
