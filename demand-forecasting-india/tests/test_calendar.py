"""Validate the calendar engine against published festival dates (+/- 1 day for observance rules)."""
import pandas as pd
import pytest

from demand_india import calendar_india as ci

# published dates (Drik/Government calendars); tolerance 1 day
KNOWN = {
    "raksha_bandhan": {2019: "08-15", 2020: "08-03", 2021: "08-22", 2022: "08-11", 2023: "08-30", 2024: "08-19", 2025: "08-09"},
    "ganesh_chaturthi": {2019: "09-02", 2020: "08-22", 2021: "09-10", 2022: "08-31", 2023: "09-19", 2024: "09-07", 2025: "08-27"},
    "navratri_start": {2019: "09-29", 2020: "10-17", 2021: "10-07", 2022: "09-26", 2023: "10-15", 2024: "10-03", 2025: "09-22"},
    "karva_chauth": {2019: "10-17", 2020: "11-04", 2021: "10-24", 2022: "10-13", 2023: "11-01", 2024: "10-20", 2025: "10-10"},
    "dhanteras": {2020: "11-13", 2021: "11-02", 2022: "10-22", 2023: "11-10", 2024: "10-29", 2025: "10-18"},
    "dev_uthani_ekadashi": {2019: "11-08", 2020: "11-25", 2021: "11-14", 2022: "11-04", 2023: "11-23", 2024: "11-12", 2025: "11-01"},
    "devshayani_ekadashi": {2019: "07-12", 2020: "07-01", 2021: "07-20", 2022: "07-10", 2023: "06-29", 2024: "07-17", 2025: "07-06"},
    "akshaya_tritiya": {2019: "05-07", 2020: "04-26", 2021: "05-14", 2022: "05-03", 2023: "04-22", 2024: "05-10", 2025: "04-30"},
    "ugadi_gudi_padwa": {2020: "03-25", 2021: "04-13", 2022: "04-02", 2023: "03-22", 2024: "04-09", 2025: "03-30"},
    "diwali": {2019: "10-27", 2020: "11-14", 2021: "11-04", 2022: "10-24", 2023: "11-12", 2024: "10-31", 2025: "10-20"},
    "makar_sankranti": {2021: "01-14", 2022: "01-14", 2023: "01-15", 2024: "01-15", 2025: "01-14"},
}


@pytest.fixture(scope="module")
def ft():
    return ci.festival_table(2016, 2030)


@pytest.mark.parametrize("fest", list(KNOWN))
def test_festival_dates_within_one_day(ft, fest):
    for year, md in KNOWN[fest].items():
        got = ft[(ft.festival == fest) & (ft.year == year)]["date"].iloc[0]
        want = pd.Timestamp(f"{year}-{md}")
        assert abs((got - want).days) <= 1, f"{fest} {year}: got {got.date()} want {want.date()}"


def test_adhik_months_match_known_leap_months():
    pt = ci.panchang(2016, 2030)
    ad = pt[pt.is_adhik_maas]
    spans = {(g.index.min().date().isoformat(), g.lunar_month.iloc[0]) for _, g in ad.groupby("lunar_month_seq")}
    assert ("2018-05-16", "Jyeshtha") in spans
    assert ("2020-09-18", "Ashwin") in spans
    assert ("2023-07-18", "Shravana") in spans
    assert ("2026-05-17", "Jyeshtha") in spans


def test_wedding_season_flags():
    cal = ci.calendar_frame(pd.DatetimeIndex(["2025-07-15", "2025-12-20", "2025-11-25", "2026-06-01", "2026-02-10", "2025-04-20"]))
    s = cal.is_wedding_season.tolist()
    assert s == [0, 0, 1, 0, 1, 1]  # Chaturmas, Kharmas, open, Adhik-maas, open, open
    assert cal.loc["2025-07-15", "is_chaturmas"] == 1
    assert cal.loc["2025-12-20", "is_kharmas"] == 1


def test_calendar_is_deterministic_function_of_date_only():
    a = ci.calendar_frame(pd.date_range("2025-10-01", "2025-11-30"))
    b = ci.calendar_frame(pd.date_range("2025-10-15", "2025-11-15"))
    pd.testing.assert_frame_equal(a.loc["2025-10-15":"2025-11-15"], b)


def test_festival_alignment_is_always_far_in_the_past():
    lag = ci.festival_alignment(pd.date_range("2019-01-01", "2026-12-31"))
    assert lag.min() >= 300  # >> 28-day horizon -> safe
