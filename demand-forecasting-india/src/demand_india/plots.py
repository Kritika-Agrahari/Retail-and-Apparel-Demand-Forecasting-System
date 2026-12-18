"""Report figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import calendar_india as ci  # noqa: E402

COL = {"actual": "#222222", "india": "#d9480f", "greg": "#1c7ed6", "naive": "#868e96", "band": "#ffa94d"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})


def fig_festival_drift(out: Path):
    """Why a Gregorian 'month' feature is not enough: festival dates wander across the year."""
    ft = ci.festival_table(2018, 2027)
    names = ["diwali", "dhanteras", "raksha_bandhan", "ganesh_chaturthi", "navratri_start", "holi",
             "akshaya_tritiya", "eid_ul_fitr", "dev_uthani_ekadashi", "makar_sankranti"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, n in enumerate(names):
        g = ft[(ft.festival == n) & ft.year.between(2018, 2026)]
        ax.scatter(g.date.dt.dayofyear, [i] * len(g), c=g.year, cmap="viridis", s=42, vmin=2018, vmax=2026)
        ax.plot([g.date.dt.dayofyear.min(), g.date.dt.dayofyear.max()], [i, i], c="#ced4da", lw=1, zorder=0)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n.replace("_", " ").title() for n in names])
    ax.set_xlabel("Day of the Gregorian year (colour = year 2018 -> 2026)")
    ax.set_title("Hindu / Islamic festivals shift by weeks every year -> 'month' alone cannot model them")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "01_festival_date_drift.png")
    plt.close(fig)


def _panel(ax, g, title, fest_dates):
    g = g.sort_values("date")
    ax.fill_between(g.date, g.p10, g.p90, color=COL["band"], alpha=0.25, label="80% interval (India model)")
    ax.plot(g.date, g.y, c=COL["actual"], lw=1.6, label="Actual")
    ax.plot(g.date, g.pred_india, c=COL["india"], lw=1.4, label="India-calendar model")
    ax.plot(g.date, g.pred_gregorian, c=COL["greg"], lw=1.1, ls="--", label="Gregorian-only model")
    ax.plot(g.date, g.pred_seasonal_naive, c=COL["naive"], lw=1.0, ls=":", label="Seasonal naive (t-364)")
    for n, d in fest_dates:
        ax.axvline(d, c="#c92a2a", lw=0.8, alpha=0.6)
        ax.text(d, ax.get_ylim()[1], " " + n, rotation=90, va="top", ha="right", fontsize=7, color="#c92a2a")
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", rotation=25)


def fig_festival_forecasts(te: pd.DataFrame, out: Path):
    ft = ci.festival_table(2024, 2027).set_index("festival")
    d_ = lambda f, y: ft[(ft.year == y)].loc[f, "date"]  # noqa: E731
    panels = [
        ("Delhi", "Sweets & Snacks", "2025-09-25", "2025-11-12", "Delhi - Sweets: Diwali 2025",
         [("Dhanteras", d_("dhanteras", 2025)), ("Diwali", d_("diwali", 2025)), ("Bhai Dooj", d_("bhai_dooj", 2025))]),
        ("Mumbai", "Jewellery", "2025-10-05", "2025-11-12", "Mumbai - Jewellery: Dhanteras/Diwali 2025",
         [("Dhanteras", d_("dhanteras", 2025)), ("Diwali", d_("diwali", 2025))]),
        ("Kolkata", "Ethnic Wear", "2025-09-10", "2025-10-31", "Kolkata - Ethnic wear: Durga Puja 2025",
         [("Navratri", d_("navratri_start", 2025)), ("Dussehra", d_("dussehra", 2025))]),
        ("Delhi", "Ethnic Wear", "2026-10-10", "2026-11-28", "Delhi - Ethnic wear: Diwali 2026 + wedding season",
         [("Diwali", d_("diwali", 2026)), ("Dev Uthani", d_("dev_uthani_ekadashi", 2026))]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for ax, (city, cat, a, b, title, fd) in zip(axes.ravel(), panels):
        g = te[(te.city == city) & (te.category == cat) & (te.date >= a) & (te.date <= b)]
        if len(g):
            _panel(ax, g, title, fd)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Held-out TEST period: forecasts made >= 28 days ahead", y=0.995)
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    fig.savefig(out / "02_festival_forecasts_test.png")
    plt.close(fig)


def fig_ablation(slices: pd.DataFrame, out: Path):
    s = slices.set_index("slice")[["india", "gregorian", "festival_aligned", "seasonal_naive"]]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    w, x = 0.2, np.arange(len(s))
    for i, (c, lab, col) in enumerate([("india", "India calendar (full)", COL["india"]), ("gregorian", "Gregorian only", COL["greg"]),
                                       ("festival_aligned", "Festival-aligned naive", "#74b816"), ("seasonal_naive", "Seasonal naive", COL["naive"])]):
        ax.barh(x + (i - 1.5) * w, s[c] * 100, height=w, color=col, label=lab)
    ax.set_yticks(x)
    ax.set_yticklabels(s.index)
    ax.invert_yaxis()
    ax.set_xlabel("WAPE % on TEST (lower is better)")
    ax.set_title("Where the Indian calendar helps: error by business period")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "03_wape_by_period.png")
    plt.close(fig)


def fig_importance(imp: pd.DataFrame, out: Path):
    top = imp.head(25).iloc[::-1]
    ind = set(ci.CALENDAR_INDIA) | {"lag_fest_aligned", "lag_fest_aligned_scaled"}
    greg = set(ci.CALENDAR_GREGORIAN)
    colr = [COL["india"] if f in ind else (COL["greg"] if f in greg else "#868e96") for f in top.feature]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.barh(top.feature, top["share"] * 100, color=colr)
    ax.set_xlabel("Share of total gain (%)")
    ax.set_title("Top-25 features  (orange = Indian calendar, blue = Gregorian, grey = lags/other)")
    fig.tight_layout()
    fig.savefig(out / "04_feature_importance.png")
    plt.close(fig)


def fig_wedding(te: pd.DataFrame, out: Path):
    g = te[te.category.isin(["Jewellery", "Ethnic Wear"])].groupby("date").agg(
        y=("y", "sum"), india=("pred_india", "sum"), greg=("pred_gregorian", "sum"), ws=("is_wedding_season", "max"),
        naive=("pred_seasonal_naive", "sum")).rolling(7, center=True, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(g.index, g.y, c=COL["actual"], lw=1.6, label="Actual (7-day avg)")
    ax.plot(g.index, g.india, c=COL["india"], lw=1.3, label="India-calendar model")
    ax.plot(g.index, g.greg, c=COL["greg"], lw=1.0, ls="--", label="Gregorian-only")
    ax.plot(g.index, g.naive, c=COL["naive"], lw=0.9, ls=":", label="Seasonal naive")
    off = g.ws < 0.5
    start = None
    for dt, o in off.items():
        if o and start is None:
            start = dt
        if (not o) and start is not None:
            ax.axvspan(start, dt, color="#e9ecef", alpha=0.9, lw=0)
            start = None
    if start is not None:
        ax.axvspan(start, g.index[-1], color="#e9ecef", alpha=0.9, lw=0)
    ax.set_title("Jewellery + Ethnic wear, all cities. Grey = non-auspicious (Chaturmas / Kharmas / Adhik maas)")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "05_wedding_season_demand.png")
    plt.close(fig)


def fig_cv(cv: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x, w = np.arange(len(cv)), 0.27
    ax.bar(x - w, cv.WAPE_india * 100, w, color=COL["india"], label="India calendar")
    ax.bar(x, cv.WAPE_gregorian * 100, w, color=COL["greg"], label="Gregorian only")
    ax.bar(x + w, cv.WAPE_seasonal_naive * 100, w, color=COL["naive"], label="Seasonal naive")
    ax.set_xticks(x)
    ax.set_xticklabels(cv.fold, rotation=12, fontsize=8)
    ax.set_ylabel("WAPE %")
    ax.set_title("Walk-forward CV (expanding window, 28-day embargo)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "06_walk_forward_cv.png")
    plt.close(fig)


def make_all(te, imp, slices, cv, outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    fig_festival_drift(out)
    fig_festival_forecasts(te, out)
    fig_ablation(slices, out)
    fig_importance(imp, out)
    fig_wedding(te, out)
    fig_cv(cv, out)
