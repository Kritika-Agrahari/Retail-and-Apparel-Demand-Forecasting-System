"""
Indian / Hindu calendar engine.

Festival dates in India follow the *lunisolar* panchang, so a festival such as Diwali
moves by up to ~3 weeks between Gregorian years. A plain `month` feature cannot
capture that. This module computes, from astronomy (PyEphem), for every day:

  * tithi (1-30), paksha (shukla/krishna)           - lunar day at sunrise (IST)
  * amanta lunar month + Adhik (leap) month flag
  * sidereal solar sign (Lahiri ayanamsa)           - for Sankranti and Kharmas
and derives:
  * major festival dates   (tithi rules + the `holidays` package for Diwali, Holi, ...)
  * wedding-season (shubh-vivah) proxy: NOT in Chaturmas, Kharmas or Adhik-maas
  * Pitru Paksha, Navratri, Ramadan, salary week, Indian ritu (season), ...

Accuracy: tithi-rule festivals are validated against published dates in
tests/test_calendar.py (+/-1 day tolerance, because real observance can depend on
pradosh/moonrise timing). Wedding season is a *proxy* - actual muhurat dates vary
by regional panchang.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache

import ephem
import holidays as _holidays
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------
# Astronomy helpers
# ----------------------------------------------------------------------------------
LAHIRI_AYANAMSA_J2000 = 23.85  # degrees; sidereal longitude = ecliptic(J2000) - 23.85
SUNRISE_UTC, NOON_UTC, EVENING_UTC = "00:30", "06:30", "12:30"  # 06:00, 12:00, 18:00 IST

MONTH_NAMES = ["Chaitra", "Vaishakha", "Jyeshtha", "Ashadha", "Shravana", "Bhadrapada",
               "Ashwin", "Kartika", "Margashirsha", "Pausha", "Magha", "Phalguna"]


def _ecl_lon(body, when) -> float:
    body.compute(when)
    return float(ephem.Ecliptic(body).lon) * 180.0 / np.pi  # J2000 ecliptic longitude, deg


def _sun_sidereal(when) -> float:
    return (_ecl_lon(ephem.Sun(), when) - LAHIRI_AYANAMSA_J2000) % 360.0


def _tithi(when) -> int:
    sun, moon = _ecl_lon(ephem.Sun(), when), _ecl_lon(ephem.Moon(), when)
    return int(((moon - sun) % 360.0) // 12.0) + 1  # 1..30


def _at(d: date, hhmm: str) -> ephem.Date:
    return ephem.Date(f"{d:%Y/%m/%d} {hhmm}")


@lru_cache(maxsize=4)
def panchang(start_year: int = 2016, end_year: int = 2030) -> pd.DataFrame:
    """Daily panchang table (index = date) for [start_year, end_year]."""
    days = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="D")
    rows = []
    for ts in days:
        d = ts.date()
        rows.append((_tithi(_at(d, SUNRISE_UTC)), _tithi(_at(d, NOON_UTC)),
                     _tithi(_at(d, EVENING_UTC)), _sun_sidereal(_at(d, SUNRISE_UTC))))
    df = pd.DataFrame(rows, index=days, columns=["tithi_sr", "tithi_noon", "tithi_eve", "sun_sid"])
    df["sun_sign"] = (df["sun_sid"] // 30).astype(int)  # 0=Mesha ... 11=Meena

    # lunar months from new moons (amanta system)
    nm, cur = [], ephem.Date(f"{start_year - 1}/11/01")
    end_e = ephem.Date(f"{end_year + 1}/02/01")
    while cur < end_e:
        cur = ephem.next_new_moon(cur)
        nm.append(cur)
    nm_dt = [pd.Timestamp(n.datetime()) for n in nm]
    start_sign = [int(_sun_sidereal(n) // 30) for n in nm]
    month_name, adhik = [], []
    for i in range(len(nm) - 1):
        month_name.append(MONTH_NAMES[(start_sign[i] + 1) % 12])
        adhik.append(start_sign[i] == start_sign[i + 1])  # no sankranti inside the month => Adhik
    sunrise_ts = days + pd.Timedelta(minutes=30)  # 00:30 UTC == 06:00 IST sunrise reference
    edges = pd.DatetimeIndex(nm_dt)
    idx = np.searchsorted(edges.values, sunrise_ts.values, side="right") - 1
    idx = np.clip(idx, 0, len(month_name) - 1)
    df["lunar_month_seq"] = idx
    df["lunar_month"] = [month_name[i] for i in idx]
    df["is_adhik_maas"] = [adhik[i] for i in idx]
    return df


# ----------------------------------------------------------------------------------
# Festival dates
# ----------------------------------------------------------------------------------
def _tithi_date(pt: pd.DataFrame, month: str, tithi: int, ref: str = "sr") -> list[pd.Timestamp]:
    """Dates on which `tithi` prevails at the reference time in every non-Adhik `month`."""
    col = {"sr": "tithi_sr", "noon": "tithi_noon", "eve": "tithi_eve"}[ref]
    out = []
    for _, g in pt[(pt.lunar_month == month) & (~pt.is_adhik_maas)].groupby("lunar_month_seq"):
        hit = g.index[g[col] == tithi]
        if len(hit):
            out.append(hit[0])
        else:  # tithi skipped (kshaya) at this reference time: first day already past it
            past = g[col].values > tithi
            if past.any():
                out.append(g.index[past.argmax()])
    return out


def _solar_ingress(pt: pd.DataFrame, sign: int) -> list[pd.Timestamp]:
    """
    Sankranti observance day. The Sun's ingress happened within the 24h before the first
    sunrise in `sign`; if it was before sunset (18:00 IST) of the previous day, that day
    is the Sankranti day, else the next day.
    """
    s = pt["sun_sign"].values
    idx = np.where((s[1:] == sign) & (s[:-1] != sign))[0] + 1
    out = []
    for i in idx:
        prev = pt.index[i - 1]
        in_sign_prev_evening = int(_sun_sidereal(_at(prev.date(), EVENING_UTC)) // 30) == sign
        out.append(prev if in_sign_prev_evening else pt.index[i])
    return out


@lru_cache(maxsize=4)
def festival_table(start_year: int = 2016, end_year: int = 2030) -> pd.DataFrame:
    """Long table: festival, date, year. Lunar, solar, Islamic and fixed-date festivals."""
    pt = panchang(start_year, end_year)
    rec: list[tuple[str, pd.Timestamp]] = []

    def add(name, dates):
        rec.extend((name, pd.Timestamp(d)) for d in dates)

    # --- lunisolar (tithi rules) ---
    add("ugadi_gudi_padwa", _tithi_date(pt, "Chaitra", 1, "sr"))
    add("akshaya_tritiya", _tithi_date(pt, "Vaishakha", 3, "sr"))
    add("devshayani_ekadashi", _tithi_date(pt, "Ashadha", 11, "sr"))
    add("raksha_bandhan", _tithi_date(pt, "Shravana", 15, "noon"))
    add("ganesh_chaturthi", _tithi_date(pt, "Bhadrapada", 4, "noon"))
    add("navratri_start", _tithi_date(pt, "Ashwin", 1, "sr"))
    add("karva_chauth", _tithi_date(pt, "Ashwin", 19, "eve"))
    add("dhanteras", _tithi_date(pt, "Ashwin", 28, "eve"))
    add("bhai_dooj", _tithi_date(pt, "Kartika", 2, "sr"))
    add("chhath_puja", _tithi_date(pt, "Kartika", 6, "sr"))
    add("dev_uthani_ekadashi", _tithi_date(pt, "Kartika", 11, "sr"))
    add("sarvapitri_amavasya", _tithi_date(pt, "Bhadrapada", 30, "sr"))

    # --- from the `holidays` package (precomputed lunisolar + Islamic dates) ---
    hmap = {"Diwali": "diwali", "Dussehra": "dussehra", "Holi": "holi",
            "Janmashtami": "janmashtami", "Id-ul-Fitr": "eid_ul_fitr", "Maha Shivaratri": "maha_shivaratri",
            "Ram Navami": "ram_navami", "Id-ul-Zuha": "eid_ul_adha", "Guru Nanak": "guru_nanak_jayanti"}
    hol = _holidays.India(years=range(start_year, end_year + 1))
    for d, nm_ in hol.items():
        for key, tag in hmap.items():
            if key in nm_:
                add(tag, [d])
    # --- solar festivals ---
    add("makar_sankranti", _solar_ingress(pt, 9))  # Sun enters Makara (sidereal)
    add("baisakhi", _solar_ingress(pt, 0))         # Sun enters Mesha
    # --- fixed civil / Christian dates ---
    for y in range(start_year, end_year + 1):
        add("republic_day", [f"{y}-01-26"])
        add("independence_day", [f"{y}-08-15"])
        add("christmas", [f"{y}-12-25"])
        add("new_year_eve", [f"{y}-12-31"])
    df = pd.DataFrame(rec, columns=["festival", "date"]).drop_duplicates()
    df["year"] = df.date.dt.year
    df = df.sort_values(["festival", "date"]).groupby(["festival", "year"], as_index=False).first()
    return df.sort_values(["festival", "date"]).reset_index(drop=True)


# Festivals used as model features / anchors (major retail-relevant ones)
MAJOR_FESTIVALS = ["makar_sankranti", "holi", "ugadi_gudi_padwa", "akshaya_tritiya", "eid_ul_fitr",
                   "raksha_bandhan", "janmashtami", "ganesh_chaturthi", "navratri_start", "dussehra",
                   "karva_chauth", "dhanteras", "diwali", "bhai_dooj", "dev_uthani_ekadashi", "christmas"]
# lunisolar / Islamic ones: same festival last year is NOT 364 days back (shifts 10-20 days/yr)
MOVING_FESTIVALS = [f for f in MAJOR_FESTIVALS if f not in ("makar_sankranti", "christmas")]
OFFSET_CLIP = 45


def festival_offsets(dates: pd.DatetimeIndex, festivals=MAJOR_FESTIVALS) -> pd.DataFrame:
    """Signed day offset (date - nearest occurrence) per festival, NaN beyond +/-OFFSET_CLIP."""
    ft = festival_table(min(int(dates.year.min()) - 1, 2016), max(int(dates.year.max()) + 1, 2030))
    out = {}
    d = dates.values.astype("datetime64[D]")
    for f in festivals:
        occ = np.sort(ft.loc[ft.festival == f, "date"].values.astype("datetime64[D]"))
        pos = np.searchsorted(occ, d)
        prev = occ[np.clip(pos - 1, 0, len(occ) - 1)]
        nxt = occ[np.clip(pos, 0, len(occ) - 1)]
        dp, dn = (d - prev).astype(int), (d - nxt).astype(int)
        off = np.where(np.abs(dp) <= np.abs(dn), dp, dn)
        out[f"off_{f}"] = np.where(np.abs(off) <= OFFSET_CLIP, off, np.nan)
    return pd.DataFrame(out, index=dates)


def festival_alignment(dates: pd.DatetimeIndex, window=(-21, 10), default_lag: int = 364) -> pd.Series:
    """
    Days to look back so a date lands on the *same position relative to the same festival
    last year* (e.g. 3 days before Diwali-2025 -> 3 days before Diwali-2024).
    Outside festival windows falls back to 364 (same weekday last year).
    Always > 300 days, hence strictly causal for any forecast horizon <= 28.
    """
    ft = festival_table(min(int(dates.year.min()) - 2, 2016), max(int(dates.year.max()) + 1, 2030))
    d = dates.values.astype("datetime64[D]")
    best_abs = np.full(len(d), 10 ** 6)
    lag = np.full(len(d), default_lag, dtype=int)
    for f in MOVING_FESTIVALS:
        occ = ft.loc[ft.festival == f].sort_values("date")["date"].values.astype("datetime64[D]")
        if len(occ) < 2:
            continue
        pos = np.searchsorted(occ, d)
        for c in (np.clip(pos - 1, 0, len(occ) - 1), np.clip(pos, 0, len(occ) - 1)):
            off = (d - occ[c]).astype(int)
            delta = (occ[c] - occ[np.clip(c - 1, 0, None)]).astype(int)
            ok = (off >= window[0]) & (off <= window[1]) & (c >= 1) & (np.abs(off) < best_abs)
            ok &= (delta > 300) & (delta < 420)
            lag = np.where(ok, delta, lag)
            best_abs = np.where(ok, np.abs(off), best_abs)
    return pd.Series(lag, index=dates, name="festival_lag_days")


# ----------------------------------------------------------------------------------
# Daily calendar feature frame
# ----------------------------------------------------------------------------------
INDIAN_RITU = {1: "Shishir", 2: "Shishir", 3: "Vasant", 4: "Vasant", 5: "Grishma", 6: "Grishma",
               7: "Varsha", 8: "Varsha", 9: "Sharad", 10: "Sharad", 11: "Hemant", 12: "Hemant"}
RITU_CODE = {"Vasant": 0, "Grishma": 1, "Varsha": 2, "Sharad": 3, "Hemant": 4, "Shishir": 5}

CALENDAR_GREGORIAN = ["dow", "dom", "month", "woy", "doy", "is_weekend", "month_sin", "month_cos",
                      "doy_sin", "doy_cos", "dow_sin", "dow_cos"]
CALENDAR_INDIA = (["tithi", "paksha", "is_ekadashi", "is_purnima", "is_amavasya", "lunar_month_idx",
                   "is_adhik_maas", "is_kharmas", "is_chaturmas", "is_pitru_paksha", "is_navratri",
                   "is_wedding_season", "wedding_day_in_season", "days_to_wedding_season_end",
                   "ritu", "is_salary_week", "is_month_end", "is_ramadan", "is_summer_vacation",
                   "fest_offset_nearest", "fest_id_nearest"]
                  + [f"off_{f}" for f in MAJOR_FESTIVALS])


def _is_ramadan(dates: pd.DatetimeIndex, ft: pd.DataFrame) -> np.ndarray:
    """Ramadan = the 30 days before Eid-ul-Fitr (Islamic calendar, via `holidays` Eid dates)."""
    dv = dates.values
    out = np.zeros(len(dv), bool)
    for e in ft.loc[ft.festival == "eid_ul_fitr", "date"].values:
        out |= (dv >= e - np.timedelta64(30, "D")) & (dv < e)
    return out


def calendar_frame(dates) -> pd.DataFrame:
    """All deterministic (known-in-advance) calendar features for `dates`."""
    dates = pd.DatetimeIndex(dates).normalize()
    y0, y1 = min(int(dates.year.min()) - 1, 2016), max(int(dates.year.max()) + 1, 2030)
    pt = panchang(y0, y1).reindex(dates)
    df = pd.DataFrame(index=dates)
    # ---- Gregorian ----
    df["dow"], df["dom"], df["month"] = dates.dayofweek, dates.day, dates.month
    df["woy"] = dates.isocalendar().week.astype(int).values
    df["doy"] = dates.dayofyear
    df["is_weekend"] = (df.dow >= 5).astype(int)
    for nm_, v, per in [("month", df.month, 12), ("doy", df.doy, 365.25), ("dow", df.dow, 7)]:
        df[f"{nm_}_sin"], df[f"{nm_}_cos"] = np.sin(2 * np.pi * v / per), np.cos(2 * np.pi * v / per)
    # ---- lunar ----
    df["tithi"] = pt.tithi_sr.values
    df["paksha"] = (df.tithi > 15).astype(int)  # 0 shukla, 1 krishna
    df["is_ekadashi"] = df.tithi.isin([11, 26]).astype(int)
    df["is_purnima"] = (df.tithi == 15).astype(int)
    df["is_amavasya"] = (df.tithi == 30).astype(int)
    df["lunar_month_idx"] = pt.lunar_month.map({m: i for i, m in enumerate(MONTH_NAMES)}).astype(int).values
    df["is_adhik_maas"] = pt.is_adhik_maas.astype(int).values
    # ---- Kharmas: Sun in Dhanu (240-270) or Meena (330-360) sidereal ----
    sid = pt.sun_sid.values
    df["is_kharmas"] = (((sid >= 240) & (sid < 270)) | ((sid >= 330) & (sid < 360))).astype(int)
    # ---- Chaturmas: Devshayani Ekadashi (inclusive) -> Dev Uthani Ekadashi (exclusive) ----
    ft = festival_table(y0, y1)
    ds = ft.loc[ft.festival == "devshayani_ekadashi", "date"].sort_values().values
    du = ft.loc[ft.festival == "dev_uthani_ekadashi", "date"].sort_values().values
    dv = dates.values
    chat = np.zeros(len(dates), bool)
    for s in ds:
        e = du[du > s]
        if len(e):
            chat |= (dv >= s) & (dv < e[0])
    df["is_chaturmas"] = chat.astype(int)
    # ---- Pitru Paksha: 15 days ending Sarvapitri Amavasya ----
    pit = np.zeros(len(dates), bool)
    for s in ft.loc[ft.festival == "sarvapitri_amavasya", "date"].values:
        pit |= (dv > s - np.timedelta64(15, "D")) & (dv <= s)
    df["is_pitru_paksha"] = pit.astype(int)
    nav = np.zeros(len(dates), bool)
    for s in ft.loc[ft.festival == "navratri_start", "date"].values:
        nav |= (dv >= s) & (dv < s + np.timedelta64(9, "D"))
    df["is_navratri"] = nav.astype(int)
    # ---- Wedding season proxy ----
    df["is_wedding_season"] = ((df.is_chaturmas == 0) & (df.is_kharmas == 0) & (df.is_adhik_maas == 0)).astype(int)
    # run-length counters must NOT depend on the requested date range -> compute on the full panchang range
    full = pd.date_range(f"{y0}-01-01", f"{y1}-12-31", freq="D")
    sid_f = panchang(y0, y1)["sun_sid"].values
    fv = full.values
    chat_f = np.zeros(len(full), bool)
    for s_ in ds:
        e_ = du[du > s_]
        if len(e_):
            chat_f |= (fv >= s_) & (fv < e_[0])
    pf = panchang(y0, y1)
    ws = (~chat_f & ~(((sid_f >= 240) & (sid_f < 270)) | ((sid_f >= 330) & (sid_f < 360))) & ~pf.is_adhik_maas.values).astype(int)
    run, to_end = np.zeros(len(ws), int), np.zeros(len(ws), int)
    c = 0
    for i in range(len(ws)):
        c = c + 1 if ws[i] else 0
        run[i] = c
    c = 0
    for i in range(len(ws) - 1, -1, -1):
        c = c + 1 if ws[i] else 0
        to_end[i] = c
    df["wedding_day_in_season"] = pd.Series(run, index=full).reindex(dates).values
    df["days_to_wedding_season_end"] = pd.Series(to_end, index=full).reindex(dates).values
    # ---- other Indian context ----
    df["ritu"] = pd.Series(dates.month, index=dates).map(INDIAN_RITU).map(RITU_CODE).values
    df["is_salary_week"] = (dates.day <= 7).astype(int)
    df["is_month_end"] = (dates.day >= 26).astype(int)
    df["is_ramadan"] = _is_ramadan(dates, ft).astype(int)
    df["is_summer_vacation"] = np.isin(dates.month, [5, 6]).astype(int)
    # ---- festival offsets ----
    fo = festival_offsets(dates)
    df = pd.concat([df, fo], axis=1)
    arr = np.where(np.isnan(fo.abs().values), 10 ** 6, fo.abs().values)
    j = arr.argmin(axis=1)
    near = fo.values[np.arange(len(fo)), j]
    near = np.where(arr.min(axis=1) > OFFSET_CLIP, np.nan, near)
    df["fest_offset_nearest"] = near
    df["fest_id_nearest"] = np.where(np.isnan(near), -1, j)
    return df
