"""Streamlit dashboard: streamlit run app/dashboard.py."""
import base64
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from demand_india import calendar_india as ci  # noqa: E402
from demand_india import config as C  # noqa: E402
from demand_india.data import load_csv  # noqa: E402
from demand_india.forecast import forecast  # noqa: E402
from demand_india.model import load_bundle  # noqa: E402

st.set_page_config(page_title="India Demand Intelligence", page_icon="🇮🇳", layout="wide")

THEMES = {
    "Light": {
        "background": "#faf7f1",
        "surface": "#fffdf9",
        "text": "#282331",
        "muted": "#756e7b",
        "border": "#e9e1d6",
        "accent": "#bd6c23",
        "accent_bright": "#e49a35",
        "actual": "#5b6475",
        "grid": "#e9e2d9",
        "hero_start": "#2b1938",
        "hero_end": "#6d342e",
        "hero_text": "#fff9ec",
        "hero_muted": "#f0d8c1",
    },
    "Dark": {
        "background": "#17111f",
        "surface": "#241b2d",
        "text": "#f4edf7",
        "muted": "#b9adbf",
        "border": "#40334b",
        "accent": "#f0ac48",
        "accent_bright": "#ffd27c",
        "actual": "#c3b9ce",
        "grid": "#40364a",
        "hero_start": "#21152d",
        "hero_end": "#4b252a",
        "hero_text": "#fff8ec",
        "hero_muted": "#e7d2c2",
    },
}


@st.cache_data(show_spinner="Loading sales history and forecasting...")
def load_data():
    history = load_csv(C.DATA_PATH)
    predictions = forecast(history, load_bundle(C.ARTIFACTS / "model.joblib"), C.HORIZON)
    return history, predictions


def style_dashboard(theme):
    st.markdown(
        f"""
        <style>
        .stApp {{ background: {theme["background"]}; color: {theme["text"]}; }}
        [data-testid="stHeader"] {{ background: {theme["background"]}; }}
        [data-testid="stToolbar"] {{ right: 1rem; }}
        .main .block-container {{ max-width: 1440px; padding-top: 1.5rem; padding-bottom: 3rem; }}
        h1, h2, h3, p, label {{ color: {theme["text"]}; }}
        h1 {{ letter-spacing: -0.04em; font-weight: 750; }}
        h2, h3 {{ letter-spacing: -0.025em; }}
        [data-testid="stCaptionContainer"] p, [data-testid="stMarkdownContainer"] small {{
            color: {theme["muted"]};
        }}
        [data-testid="stMetric"] {{
            background: {theme["surface"]}; border: 1px solid {theme["border"]};
            border-radius: 14px; padding: 1rem 1.1rem;
        }}
        [data-testid="stMetricLabel"] p {{ color: {theme["muted"]}; }}
        [data-testid="stMetricValue"] {{ color: {theme["text"]}; }}
        [data-testid="stTabs"] [role="tablist"] {{ gap: .5rem; }}
        [data-testid="stTabs"] button[role="tab"] {{
            border-radius: 10px 10px 0 0; color: {theme["muted"]};
        }}
        [data-testid="stTabs"] button[aria-selected="true"] {{
            color: {theme["accent"]}; border-bottom-color: {theme["accent"]};
        }}
        div[data-baseweb="select"] > div, [data-testid="stDataFrame"],
        [data-testid="stImage"] img {{
            border: 1px solid {theme["border"]}; border-radius: 10px;
        }}
        [data-testid="stImage"] img {{ border-radius: 12px; }}
        div[data-testid="stDownloadButton"] button {{
            border: 1px solid {theme["accent"]}; border-radius: 9px;
        }}
        [data-testid="stButton"] > button {{
            border-radius: 10px; transition: transform .18s ease, box-shadow .18s ease;
        }}
        [data-testid="stButton"] > button:hover {{
            transform: translateY(-2px); box-shadow: 0 8px 22px rgba(55, 33, 48, .16);
        }}
        .landing-hero {{
            position: relative; display: grid; grid-template-columns: 1.15fr .85fr;
            align-items: center; gap: 2rem; min-height: 440px; overflow: hidden;
            padding: clamp(2rem, 5vw, 4.5rem); margin: .5rem 0 1.5rem;
            color: {theme["hero_text"]}; border: 1px solid rgba(255,255,255,.13);
            border-radius: 28px;
            background: linear-gradient(125deg, {theme["hero_start"]}, {theme["hero_end"]});
            box-shadow: 0 22px 60px rgba(31, 18, 38, .18);
        }}
        .landing-hero:before, .landing-hero:after {{
            position: absolute; content: ""; pointer-events: none; border-radius: 50%;
            filter: blur(1px); animation: glow-drift 9s ease-in-out infinite alternate;
        }}
        .landing-hero:before {{
            width: 340px; height: 340px; right: 12%; top: -190px;
            background: radial-gradient(circle, rgba(247,181,79,.28), transparent 68%);
        }}
        .landing-hero:after {{
            width: 280px; height: 280px; left: 28%; bottom: -210px;
            background: radial-gradient(circle, rgba(255,229,174,.16), transparent 70%);
            animation-delay: -3s;
        }}
        .landing-copy, .landing-art {{ position: relative; z-index: 1; }}
        .landing-copy {{ animation: rise-in .7s cubic-bezier(.2,.7,.2,1) both; }}
        .landing-kicker {{
            margin: 0 0 1rem; color: {theme["accent_bright"]};
            font-size: .78rem; font-weight: 750; letter-spacing: .16em; text-transform: uppercase;
        }}
        .landing-hero h1 {{
            max-width: 720px; margin: 0; color: {theme["hero_text"]};
            font-size: clamp(2.6rem, 5.3vw, 4.8rem); line-height: 1.04;
            letter-spacing: -.055em; font-weight: 780;
        }}
        .landing-description {{
            max-width: 570px; margin: 1.25rem 0 0; color: {theme["hero_muted"]};
            font-size: 1.08rem; line-height: 1.7;
        }}
        .landing-art {{ min-height: 330px; animation: rise-in .85s .12s both; }}
        .festival-float {{
            position: absolute; width: min(62%, 250px); overflow: hidden;
            border: 3px solid rgba(255,255,255,.76); border-radius: 17px;
            box-shadow: 0 24px 60px rgba(10, 7, 16, .38);
            animation: card-float 6s ease-in-out infinite;
        }}
        .festival-float img {{ display: block; width: 100%; height: auto; }}
        .festival-float.diwali {{ top: 0; left: 14%; transform: rotate(-8deg); }}
        .festival-float.wedding {{
            top: 24%; right: 0; width: min(61%, 240px);
            transform: rotate(8deg); animation-delay: -2s;
        }}
        .festival-float.season {{
            bottom: -1%; left: 4%; width: min(54%, 210px);
            transform: rotate(-3deg); animation-delay: -4s;
        }}
        .landing-stats {{
            display: flex; flex-wrap: wrap; gap: .75rem; margin-top: 1.6rem;
        }}
        .landing-stat {{
            padding: .6rem .85rem; border: 1px solid rgba(255,255,255,.19);
            border-radius: 999px; background: rgba(255,255,255,.08);
            color: {theme["hero_text"]}; font-size: .88rem;
        }}
        .landing-section-title {{ margin: 2rem 0 .4rem; }}
        .landing-feature-grid {{
            display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem; margin: 1rem 0 1.5rem;
        }}
        .landing-feature {{
            min-height: 150px; padding: 1.25rem; border: 1px solid {theme["border"]};
            border-radius: 16px; background: {theme["surface"]};
            animation: rise-in .6s both;
        }}
        .landing-feature:nth-child(2) {{ animation-delay: .12s; }}
        .landing-feature:nth-child(3) {{ animation-delay: .24s; }}
        .landing-feature-icon {{ font-size: 1.45rem; }}
        .landing-feature h3 {{ margin: .55rem 0 .35rem; font-size: 1.05rem; }}
        .landing-feature p {{ margin: 0; color: {theme["muted"]}; line-height: 1.55; }}
        @keyframes rise-in {{
            from {{ opacity: 0; transform: translateY(18px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes card-float {{
            0%, 100% {{ translate: 0 0; }}
            50% {{ translate: 0 -12px; }}
        }}
        @keyframes glow-drift {{
            from {{ transform: translate3d(-10px, 0, 0) scale(.96); }}
            to {{ transform: translate3d(16px, 12px, 0) scale(1.05); }}
        }}
        @media (max-width: 760px) {{
            .landing-hero {{ grid-template-columns: 1fr; min-height: auto; }}
            .landing-art {{ min-height: 300px; margin-top: .5rem; }}
            .landing-feature-grid {{ grid-template-columns: 1fr; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            *, *:before, *:after {{
                animation-duration: .01ms !important; animation-iteration-count: 1 !important;
                scroll-behavior: auto !important; transition-duration: .01ms !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def image_data_uri(filename):
    image_path = ROOT / "app" / "assets" / "festivals" / filename
    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{image_data}"


def render_landing_page():
    diwali_image = image_data_uri("01-diwali.jpg")
    wedding_image = image_data_uri("16-wedding-season.jpg")
    season_image = image_data_uri("18-chaturmas.jpg")
    st.markdown(
        f"""
        <section class="landing-hero">
          <div class="landing-copy">
            <p class="landing-kicker">Festival-aware retail forecasting</p>
            <h1>See demand before the season begins.</h1>
            <p class="landing-description">
              Explore 28-day forecasts shaped by Indian festivals, wedding seasons,
              and the rhythms of local retail.
            </p>
            <div class="landing-stats">
              <span class="landing-stat">10 Indian cities</span>
              <span class="landing-stat">8 retail categories</span>
              <span class="landing-stat">28-day outlook</span>
            </div>
          </div>
          <div class="landing-art" aria-label="Festival and season artwork">
            <div class="festival-float diwali"><img src="{diwali_image}" alt="Diwali festival card"></div>
            <div class="festival-float wedding"><img src="{wedding_image}" alt="Wedding season card"></div>
            <div class="festival-float season"><img src="{season_image}" alt="Chaturmas season card"></div>
          </div>
        </section>
        <h2 class="landing-section-title" id="how-it-works">A forecast made for India’s calendar</h2>
        <p>From seasonal planning to daily demand, explore the signals behind your next decision.</p>
        <div class="landing-feature-grid">
          <article class="landing-feature">
            <span class="landing-feature-icon">🪔</span>
            <h3>Festival-aware signals</h3>
            <p>Follow shifting festival dates instead of relying on fixed Gregorian assumptions.</p>
          </article>
          <article class="landing-feature">
            <span class="landing-feature-icon">📈</span>
            <h3>Plan the next 28 days</h3>
            <p>Compare recent sales with a forecast and its prediction range by city and category.</p>
          </article>
          <article class="landing-feature">
            <span class="landing-feature-icon">🗓️</span>
            <h3>Explore seasons</h3>
            <p>Review key dates, wedding-season availability, and the supplied festival collection.</p>
          </article>
        </div>
        """,
        unsafe_allow_html=True,
    )
    action, note = st.columns([1.3, 3.7], vertical_alignment="center")
    with action:
        if st.button(
            "Explore the dashboard  →",
            type="primary",
            use_container_width=True,
            key="open_dashboard",
        ):
            st.session_state["app_view"] = "dashboard"
            st.rerun()
    with note:
        st.caption(
            "Demo uses synthetic sales data. Treat its accuracy metrics as pipeline results, "
            "not a guarantee for your business."
        )


current_view = st.session_state.setdefault("app_view", "home")
heading, appearance = st.columns([5, 1.2], vertical_alignment="center")
with heading:
    if current_view == "dashboard":
        if st.button("← Landing page", key="back_to_landing"):
            st.session_state["app_view"] = "home"
            st.rerun()
        st.title("India demand intelligence")
        st.caption("Indian-calendar-aware retail forecasting")
    else:
        st.markdown("**INDIA DEMAND INTELLIGENCE** · FORECAST STUDIO")
with appearance:
    selected_theme = st.radio(
        "Appearance",
        ["Light", "Dark"],
        horizontal=True,
        label_visibility="collapsed",
        key="dashboard_theme",
    )

theme = THEMES[selected_theme]
style_dashboard(theme)

if current_view == "home":
    render_landing_page()
    st.stop()

history, predictions = load_data()

forecast_tab, calendar_tab, report_tab = st.tabs(
    ["Demand forecast", "Festival calendar", "Model report"]
)

with forecast_tab:
    city_col, category_col = st.columns(2)
    city = city_col.selectbox("City", sorted(history.city.unique()))
    category = category_col.selectbox("Category", sorted(history.category.unique()))

    selected_history = history[
        (history.city == city) & (history.category == category)
    ].tail(120)
    selected_forecast = predictions[
        (predictions.city == city) & (predictions.category == category)
    ]

    if selected_forecast.empty:
        st.warning("No forecast is available for this city and category.")
    else:
        peak = selected_forecast.loc[selected_forecast.forecast.idxmax()]
        total = selected_forecast.forecast.sum()
        metric_cols = st.columns(4)
        metric_cols[0].metric("28-day forecast", f"{total:,.0f} units")
        metric_cols[1].metric(
            "Daily average", f"{selected_forecast.forecast.mean():,.0f} units"
        )
        metric_cols[2].metric(
            "Peak demand day", peak.date.strftime("%d %b"),
            f"{peak.forecast:,.0f} units",
        )
        metric_cols[3].metric("Held-out test WAPE", "18.8%", "Indian calendar model")

        figure = go.Figure()
        figure.add_scatter(
            x=selected_history.date,
            y=selected_history.units_sold,
            name="Actual",
            line=dict(color=theme["actual"], width=1.8),
        )
        figure.add_scatter(
            x=selected_forecast.date,
            y=selected_forecast.p90,
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
        figure.add_scatter(
            x=selected_forecast.date,
            y=selected_forecast.p10,
            fill="tonexty",
            fillcolor="rgba(219, 139, 49, 0.18)",
            line=dict(width=0),
            name="80% prediction interval",
        )
        figure.add_scatter(
            x=selected_forecast.date,
            y=selected_forecast.forecast,
            name="Forecast",
            line=dict(color=theme["accent"], width=3),
        )
        calendar_events = ci.festival_table(2026, 2027)
        visible_events = calendar_events[
            (calendar_events.date >= selected_history.date.min())
            & (calendar_events.date <= selected_forecast.date.max())
            & calendar_events.festival.isin(ci.MAJOR_FESTIVALS)
        ]
        for _, event in visible_events.iterrows():
            figure.add_vline(
                x=event.date,
                line_dash="dot",
                line_color=theme["accent_bright"],
                annotation_text=event.festival.replace("_", " "),
                annotation_font_size=9,
                annotation_font_color=theme["muted"],
            )
        figure.update_layout(
            height=440,
            margin=dict(l=12, r=12, t=30, b=12),
            paper_bgcolor=theme["surface"],
            plot_bgcolor=theme["surface"],
            font=dict(color=theme["text"]),
            hovermode="x unified",
            legend=dict(orientation="h", y=1.08, x=0),
            xaxis=dict(showgrid=False, linecolor=theme["border"]),
            yaxis=dict(
                title="Units per day",
                gridcolor=theme["grid"],
                zerolinecolor=theme["grid"],
            ),
        )
        st.plotly_chart(figure, width="stretch")
        st.subheader("Daily forecast")
        st.dataframe(
            selected_forecast[["date", "forecast", "p10", "p90"]].rename(
                columns={
                    "date": "Date",
                    "forecast": "Forecast",
                    "p10": "Lower range (P10)",
                    "p90": "Upper range (P90)",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download all forecasts (CSV)",
            predictions.to_csv(index=False),
            "forecast_next_28d.csv",
        )

with calendar_tab:
    selected_year = st.selectbox("Calendar year", [2025, 2026, 2027], index=1)
    festival_table = ci.festival_table(2016, 2030)
    selected_events = festival_table[
        (festival_table.year == selected_year)
        & festival_table.festival.isin(
            ci.MAJOR_FESTIVALS + ["sarvapitri_amavasya", "chhath_puja"]
        )
    ]
    st.subheader(f"Key dates in {selected_year}")
    st.dataframe(
        selected_events[["festival", "date"]]
        .sort_values("date")
        .assign(date=lambda frame: frame.date.dt.date)
        .rename(columns={"festival": "Festival", "date": "Date"}),
        width="stretch",
        hide_index=True,
    )

    calendar = ci.calendar_frame(
        pd.date_range(f"{selected_year}-01-01", f"{selected_year}-12-31")
    )
    weekly_wedding_activity = calendar.is_wedding_season.resample("W").mean()
    wedding_figure = go.Figure(
        go.Bar(
            x=weekly_wedding_activity.index,
            y=weekly_wedding_activity.values,
            marker_color=theme["accent"],
            hovertemplate="%{x|%d %b}: %{y:.0%}<extra></extra>",
        )
    )
    wedding_figure.update_layout(
        title="Wedding-season availability by week",
        height=250,
        margin=dict(l=12, r=12, t=45, b=12),
        paper_bgcolor=theme["surface"],
        plot_bgcolor=theme["surface"],
        font=dict(color=theme["text"]),
        xaxis=dict(showgrid=False, linecolor=theme["border"]),
        yaxis=dict(
            title="Share of days",
            tickformat=".0%",
            range=[0, 1],
            gridcolor=theme["grid"],
        ),
    )
    st.plotly_chart(wedding_figure, width="stretch")
    st.caption(
        "Wedding-season proxy excludes Chaturmas, Kharmas and Adhik-maas; "
        "actual muhurat dates vary by region."
    )

    st.subheader("Festival & season collection")
    st.caption("Festival cards from the supplied image collection.")
    image_dir = ROOT / "app" / "assets" / "festivals"
    image_labels = [
        ("01-diwali.jpg", "Diwali"),
        ("02-dhanteras.jpg", "Dhanteras"),
        ("03-holi.jpg", "Holi"),
        ("04-raksha-bandhan.jpg", "Raksha Bandhan"),
        ("05-ganesh-chaturthi.jpg", "Ganesh Chaturthi"),
        ("06-navratri.jpg", "Navratri"),
        ("07-dussehra.jpg", "Dussehra"),
        ("08-karva-chauth.jpg", "Karva Chauth"),
        ("09-bhai-dooj.jpg", "Bhai Dooj"),
        ("10-eid-ul-fitr.jpg", "Eid-ul-Fitr"),
        ("11-akshaya-tritiya.jpg", "Akshaya Tritiya"),
        ("12-makar-sankranti.jpg", "Makar Sankranti"),
        ("13-janmashtami.jpg", "Janmashtami"),
        ("14-chhath-puja.jpg", "Chhath Puja"),
        ("15-dev-uthani.jpg", "Dev Uthani"),
        ("16-wedding-season.jpg", "Wedding Season"),
        ("17-kharmas.jpg", "Kharmas"),
        ("18-chaturmas.jpg", "Chaturmas"),
        ("19-pitru-paksha.jpg", "Pitru Paksha"),
        ("20-christmas.jpg", "Christmas"),
    ]
    for start in range(0, len(image_labels), 5):
        image_columns = st.columns(5)
        for column, (filename, label) in zip(
            image_columns, image_labels[start : start + 5]
        ):
            image_path = image_dir / filename
            if image_path.is_file():
                column.image(str(image_path), width="stretch")
                column.caption(label)

with report_tab:
    st.caption(
        "Held-out test results. The source dataset is synthetic; see README.md "
        "before interpreting these figures as real-world accuracy."
    )
    for image_path in sorted(C.FIGURES.glob("*.png")):
        st.image(str(image_path), width="stretch")
    for report_name in (
        "test_metrics.csv",
        "test_wape_by_slice.csv",
        "walk_forward_cv.csv",
    ):
        report_path = C.REPORTS / report_name
        if report_path.exists():
            st.subheader(report_name.replace("_", " ").removesuffix(".csv").title())
            st.dataframe(pd.read_csv(report_path), width="stretch", hide_index=True)
