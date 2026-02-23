"""
app.py  –  Vitality Leisure Park  –  Capacity Viewer
"""

import streamlit as st
import pandas as pd
import numpy as np
import json, joblib, requests
from datetime import date, timedelta
import plotly.graph_objects as go
import plotly.express as px

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Vitality Leisure Park",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Theme / CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #050d1a;
    color: #000000;
}

/* Hide default streamlit chrome */
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#071428 0%,#0d1f3c 100%);
    border-right: 1px solid #1e3a5f;
}
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }

/* Cards */
.card {
    background: linear-gradient(145deg,#0f2340,#091929);
    border: 1px solid #1e3a5f;
    border-radius: 14px;
    padding: 22px 26px;
}
.kpi-num  { font-size: 2.4rem; font-weight: 800; color: #38bdf8; line-height:1.1; }
.kpi-lbl  { font-size: 0.82rem; color: #ffffff; margin-top: 4px; }
.kpi-sub  { font-size: 0.78rem; margin-top: 6px; color: #ffffff; }
.up   { color: #4ade80; }
.down { color: #f87171; }

/* Section title */
.sec { font-size:1.15rem; font-weight:700; color:#000000;
       border-left:4px solid #000000; padding-left:10px; margin:28px 0 14px; }

/* Crowd badges */
.badge {display:inline-block; padding:4px 12px; border-radius:20px;
        font-size:.75rem; font-weight:700; margin-top:6px;}
.b-quiet    {background:#052e16; color:#4ade80; border:1px solid #16a34a;}
.b-moderate {background:#431407; color:#fb923c; border:1px solid #c2410c;}
.b-busy     {background:#450a0a; color:#f87171; border:1px solid #b91c1c;}

/* Recommendation card */
.rec {background:linear-gradient(145deg,#0c1e35,#071428);
      border:1px solid #1e3a5f; border-radius:14px;
      padding:18px 20px; margin-bottom:10px;}
.rec-rank {font-size:1.8rem; line-height:1;}
.rec-date {font-size:1.1rem; font-weight:700; color:#000000; margin-top:4px;}
.rec-detail{font-size:.84rem; color:#000000; margin-top:3px;}

/* Buttons */
.stButton>button {
    background: linear-gradient(135deg,#0ea5e9,#2563eb);
    color: white; border: none; border-radius: 10px;
    padding: 10px 28px; font-weight: 700; font-size:.95rem;
    width: 100%;
}
.stButton>button:hover {background: linear-gradient(135deg,#38bdf8,#3b82f6);}

/* selectbox / radio labels */
.stSelectbox label, .stRadio label, .stSlider label { color:#94a3b8 !important; font-size:.85rem !important; }

h1,h2,h3 {color:#e2e8f0;}
</style>
""", unsafe_allow_html=True)

# ── Load assets ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

@st.cache_data
def load_meta():
    with open("model_meta.json")  as f: meta     = json.load(f)
    with open("monthly_avg.json") as f: mon_avg  = {int(k): v for k,v in json.load(f).items()}
    with open("weekday_avg.json") as f: wd_avg   = {int(k): v for k,v in json.load(f).items()}
    ym  = pd.read_csv("yearmonth_avg.csv")
    raw = pd.read_excel("data.xlsx", parse_dates=["date"])
    return meta, mon_avg, wd_avg, ym, raw

model                    = load_model()
meta, mon_avg, wd_avg, ym_df, raw_df = load_meta()

FEATURES   = meta["features"]
TEMP_ORDER = meta["temp_order"]
MEAN_V     = meta["mean_visitors"]
WDAY_COLS  = meta["wday_cols"]
WX_COLS    = meta["wx_cols"]
TC_COLS    = meta["tc_cols"]

# ── Weather API  (Open-Meteo, no key needed) ──────────────────────────────────
LAT, LON   = 52.0833, 8.75          # Leisure City (anonymised)
CITY_NAME  = "Leisure City"

@st.cache_data(ttl=3600)
def fetch_weather(days: int = 14):
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={LAT}&longitude={LON}"
        f"&daily=weathercode,temperature_2m_max,temperature_2m_min,precipitation_sum"
        f"&timezone=Europe%2FBerlin&forecast_days={days}"
    )
    try:
        r = requests.get(url, timeout=8)
        r.raise_for_status()
        d = r.json()["daily"]
        df = pd.DataFrame(d)
        df["date"]           = pd.to_datetime(df["time"])
        df["temp_avg"]       = (df["temperature_2m_max"] + df["temperature_2m_min"]) / 2
        df["weather_label"]  = df["weathercode"].apply(_wmo)
        df["temp_category"]  = df["temp_avg"].apply(_tcat)
        return df
    except Exception:
        return None

def _wmo(c):
    if c in [0,1]:           return "sunny"
    if c in [2,3]:           return "cloudy"
    if 51<=c<=69 or 80<=c<=82: return "rainy"
    if 71<=c<=77 or 85<=c<=86: return "snowy"
    return "cloudy"

def _tcat(t):
    if t < 0:   return "freezing"
    if t < 5:   return "cold"
    if t < 12:  return "cool"
    if t < 18:  return "mild"
    if t < 25:  return "warm"
    return "hot"

def _wx_icon(w): return {"sunny":"☀️","cloudy":"⛅","rainy":"🌧️","snowy":"❄️"}.get(w,"🌤️")
def _tc_icon(t): return {"freezing":"🥶","cold":"🧊","cool":"🌬️","mild":"🌿","warm":"🌤️","hot":"🔥"}.get(t,"🌡️")

WD_FULL = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
WD_SHORT = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
MON_NAMES = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
             7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}

# ── Prediction helper ────────────────────────────────────────────────────────
def predict(dt: date, wx: str, tc: str) -> int:
    ts = pd.Timestamp(dt)
    row = {f: 0 for f in FEATURES}
    row["weekday_num"]  = ts.dayofweek
    row["is_weekend"]   = int(ts.dayofweek >= 5)
    row["month"]        = ts.month
    row["season"]       = {12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}[ts.month]
    row["month_sin"]    = np.sin(2*np.pi*ts.month/12)
    row["month_cos"]    = np.cos(2*np.pi*ts.month/12)
    row["wd_sin"]       = np.sin(2*np.pi*ts.dayofweek/7)
    row["wd_cos"]       = np.cos(2*np.pi*ts.dayofweek/7)
    row["doy_sin"]      = np.sin(2*np.pi*ts.day_of_year/365)
    row["doy_cos"]      = np.cos(2*np.pi*ts.day_of_year/365)
    row["temp_num"]     = TEMP_ORDER.get(tc, 2)
    wd_key = f"wday_{ts.dayofweek}"
    if wd_key in row: row[wd_key] = 1
    wx_key = f"wx_{wx}"
    if wx_key in row: row[wx_key] = 1
    tc_key = f"tc_{tc}"
    if tc_key in row: row[tc_key] = 1
    X = pd.DataFrame([row])[FEATURES]
    return max(0, int(round(model.predict(X)[0])))

def crowd(v):
    if v < 900:  return "quiet",    "b-quiet",    "🟢 Quiet"
    if v < 1350: return "moderate", "b-moderate", "🟡 Moderate"
    return               "busy",    "b-busy",     "🔴 Busy"

# ── Build forecast dataframe ──────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def build_forecast(n: int = 14):
    wx_df = fetch_weather(n)
    rows  = []
    for i in range(n):
        d = date.today() + timedelta(days=i)
        ts = pd.Timestamp(d)
        if wx_df is not None and i < len(wx_df):
            r   = wx_df.iloc[i]
            wx  = r["weather_label"]
            tc  = r["temp_category"]
            tmp = r["temp_avg"]
            prec= r["precipitation_sum"]
        else:
            wx, tc, tmp, prec = "cloudy","mild", None, None
        v = predict(d, wx, tc)
        cl, bcls, btxt = crowd(v)
        rows.append(dict(
            date=d, weekday=WD_FULL[ts.dayofweek], weekday_short=WD_SHORT[ts.dayofweek],
            month=ts.month, wx=wx, tc=tc, temp_val=tmp, precip=prec,
            visitors=v, crowd_level=cl, crowd_badge=btxt, crowd_cls=bcls,
        ))
    return pd.DataFrame(rows)

# ══════════════════════════════════════════════════════════════════════════════
#  NAVIGATION
# ══════════════════════════════════════════════════════════════════════════════
if "page" not in st.session_state:
    st.session_state.page = "home"

def nav(p): st.session_state.page = p

# ══════════════════════════════════════════════════════════════════════════════
#  HOME / LANDING
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "home":
    st.markdown("<br>", unsafe_allow_html=True)

    # Hero
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px 40px;">
        <div style="font-size:4rem;">💧</div>
        <h1 style="font-size:2.8rem; font-weight:800; color:#000000; margin:10px 0 6px;">
            Vitality Leisure Park
        </h1>
        <p style="font-size:1.25rem; color:#38bdf8; font-weight:600; margin:0;">
            Capacity Intelligence Viewer
        </p>
        <p style="font-size:1rem; color:#cbd5e1; margin-top:12px; max-width:520px; margin-left:auto; margin-right:auto;">
            AI-powered visitor forecasts for smarter operations and better guest experiences —
            powered by historical data and live weather from {city}.
        </p>
    </div>
    """.format(city=CITY_NAME), unsafe_allow_html=True)

    # Live weather snippet
    wx_df = fetch_weather(1)
    if wx_df is not None:
        t = wx_df.iloc[0]
        st.markdown(f"""
        <div style="text-align:center; margin-bottom:40px;">
            <span style="background:#0f2340; border:1px solid #1e3a5f; border-radius:20px;
                         padding:8px 20px; font-size:.9rem; color:#e2e8f0;">
                📍 {CITY_NAME} · Today: {_wx_icon(t['weather_label'])} {t['weather_label'].title()} · 
                {_tc_icon(t['temp_category'])} {t['temp_avg']:.0f}°C
            </span>
        </div>
        """, unsafe_allow_html=True)

    # Two big nav cards
    c1, spacer, c2 = st.columns([1, 0.1, 1])
    with c1:
        st.markdown("""
        <div class="card" style="text-align:center; padding:36px 28px; min-height:220px;">
            <div style="font-size:3rem;">📊</div>
            <h2 style="margin:10px 0 6px; font-size:1.5rem; color:#ffffff;">Manager Dashboard</h2>
            <p style="color:#ffffff; font-size:.9rem; margin-bottom:20px;">
                7-day forecast, monthly outlook, weather integration,
                staffing signals and historical trends.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.button("Open Manager Dashboard →", key="go_mgr", on_click=nav, args=("manager",))

    with c2:
        st.markdown("""
        <div class="card" style="text-align:center; padding:36px 28px; min-height:220px;">
            <div style="font-size:3rem;">🔍</div>
            <h2 style="margin:10px 0 6px; font-size:1.5rem; color:#ffffff;">Visitor Dashboard</h2>
            <p style="color:#FFFFFF; font-size:.9rem; margin-bottom:20px;">
                Tell us your preferences — we'll find your perfect day
                based on crowd levels and weather.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.button("Find My Best Day →", key="go_client", on_click=nav, args=("client",))

    # Model badge
    st.markdown(f"""
    <p style="text-align:center; color:#94a3b8; font-size:.78rem; margin-top:50px;">
        Model accuracy ≈ ±{meta['cv_mae']:.0f} visitors/day &nbsp;·&nbsp;
        R² {meta['r2']:.2f} &nbsp;·&nbsp;
    </p>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  MANAGER DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "manager":
    # Back button
    build_forecast.clear()  # ← add this line temporarily
    st.button("← Back to Home", on_click=nav, args=("home",))
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("# 📊 Manager Dashboard")
    st.markdown("*Visitor forecast and operational insights for Vitality Leisure Park*")

    fc = build_forecast(14)
    fc7 = fc.iloc[:7]

    # ── KPI row ───────────────────────────────────────────────────────────────
    total7  = fc7["visitors"].sum()
    avg7    = fc7["visitors"].mean()
    peak    = fc7.loc[fc7["visitors"].idxmax()]
    quiet   = fc7.loc[fc7["visitors"].idxmin()]
    mon_ref = mon_avg.get(date.today().month, MEAN_V)
    delta   = avg7 - mon_ref

    k1,k2,k3,k4 = st.columns(4)
    def kpi(col, num, lbl, sub="", up=None):
        arrow = ("▲ " if up else "▼ ") if up is not None else ""
        cls   = "up" if up else ("down" if up is False else "")
        col.markdown(f"""
        <div class="card">
            <div class="kpi-num">{num}</div>
            <div class="kpi-lbl">{lbl}</div>
            {'<div class="kpi-sub '+cls+'">'+arrow+sub+'</div>' if sub else ''}
        </div>""", unsafe_allow_html=True)

    kpi(k1, f"{total7:,}",  "Visitors expected this week")
    kpi(k2, f"{avg7:.0f}",  "Daily average (7 days)",
        f"vs monthly avg ({mon_ref:.0f})", up=(delta>=0))
    kpi(k3, f"{peak['visitors']:,}",
        f"Peak: {peak['weekday'][:3]} {peak['date'].strftime('%d.%m')}",
        "⚠️ Full staffing needed", up=None)
    kpi(k4, f"{quiet['visitors']:,}",
        f"Quietest: {quiet['weekday'][:3]} {quiet['date'].strftime('%d.%m')}",
        "💡 Consider promotions", up=None)

    st.markdown("")

    # ── 7-day bar chart ────────────────────────────────────────────────────
    st.markdown('<div class="sec">7-Day Visitor Forecast</div>', unsafe_allow_html=True)
    try:
        bar_colors = []
        for v in fc7["visitors"]:
            if   v < 900:  bar_colors.append("#4ade80")
            elif v < 1350: bar_colors.append("#fb923c")
            else:          bar_colors.append("#f87171")

        xlabels = [f"{str(r['weekday_short'])}" for _,r in fc7.iterrows()]
        yvals   = [int(v) for v in fc7["visitors"].tolist()]

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(x=xlabels, y=yvals, marker_color=bar_colors))
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8"),
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="#1e3a5f", title="Visitors"),
            height=360, margin=dict(t=30,b=10,l=0,r=10),
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    except Exception as e:
        st.error(f"Chart error: {e}")
        st.write("fc7 dtypes:", fc7.dtypes.to_dict())
        st.write("Sample:", fc7.head(2).to_dict())

    # ── Weather + staffing table ────────────────────────────────────────────
    st.markdown('<div class="sec">Daily Breakdown & Staffing Guide</div>', unsafe_allow_html=True)

    def staff(v):
        if v < 700:  return "Skeleton (2–3)"
        if v < 900:  return "Minimal (3–4)"
        if v < 1200: return "Standard (5–6)"
        if v < 1500: return "Full (7–8)"
        return "🔴 All hands (9+)"

    tbl = []
    for _, r in fc7.iterrows():
        tmp = f"{r['temp_val']:.0f}°C" if r["temp_val"] is not None else r["tc"].title()
        tbl.append({
            "Date":      r["date"].strftime("%a %d.%m"),
            "Weather":   f"{_wx_icon(r['wx'])} {r['wx'].title()}",
            "Temp":      f"{_tc_icon(r['tc'])} {tmp}",
            "Visitors":  f"{r['visitors']:,}",
            "Crowd":     r["crowd_badge"],
            "Staffing":  staff(r["visitors"]),
        })
    st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)

    # ── 14-day slider chart ────────────────────────────────────────────────
    st.markdown('<div class="sec">14-Day Rolling Forecast</div>', unsafe_allow_html=True)
    st.caption("Drag the range slider below to zoom in on any period.")

    fig14 = go.Figure()
    fig14.add_trace(go.Scatter(
        x=[(date.today() + timedelta(days=i)).strftime("%d.%m") for i in range(14)],
        y=fc["visitors"],
        mode="lines+markers",
        line=dict(color="#0ea5e9", width=2.5),
        marker=dict(size=7, color="#38bdf8"),
        fill="tozeroy",
        fillcolor="rgba(14,165,233,0.08)",
    ))
    fig14.add_hrect(y0=900, y1=1350, fillcolor="rgba(251,146,60,0.05)", line_width=0)
    fig14.add_hrect(y0=1350, y1=2500, fillcolor="rgba(248,113,113,0.05)", line_width=0)
    fig14.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8"),
        xaxis=dict(
            showgrid=False,
            rangeslider=dict(visible=True, bgcolor="#0f2340", thickness=0.07),
        ),
        yaxis=dict(gridcolor="#1e3a5f", title="Visitors"),
        height=380, margin=dict(t=20,b=40,l=0,r=10),
    )
    st.plotly_chart(fig14, use_container_width=True)

    # ── Monthly outlook ────────────────────────────────────────────────────
    st.markdown('<div class="sec">Monthly Visitor Outlook (Next 6 Months)</div>',
                unsafe_allow_html=True)
    st.caption("Based on historical averages adjusted for seasonality.")

    today     = date.today()
    future_months = []
    for i in range(6):
        m = (today.month - 1 + i) % 12 + 1
        y = today.year + ((today.month - 1 + i) // 12)
        avg = mon_avg.get(m, MEAN_V)
        import calendar
        days = calendar.monthrange(y, m)[1]
        future_months.append({
            "label":    f"{MON_NAMES[m]} {y}",
            "avg_day":  avg,
            "expected": int(avg * days),
            "month":    m,
        })
    fm_df = pd.DataFrame(future_months)

    fig_mon = go.Figure(go.Bar(
        x=fm_df["label"],
        y=fm_df["expected"],
        marker_color="#0ea5e9",
        marker_line_color="#38bdf8",
        marker_line_width=1.2,
        text=fm_df["expected"].apply(lambda v: f"{v:,}"),
        textposition="outside",
        textfont=dict(color="#000000", size=11),
    ))
    fig_mon.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8"),
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="#1e3a5f", title="Expected total visitors"),
        height=320, margin=dict(t=30,b=10,l=0,r=10),
    )
    st.plotly_chart(fig_mon, use_container_width=True)

    # ── Historical heatmap ─────────────────────────────────────────────────
    st.markdown('<div class="sec">Historical Heatmap — Average Visitors by Weekday × Month</div>',
                unsafe_allow_html=True)
    st.caption("Darker = more visitors. Reveals recurring patterns for scheduling.")

    raw_f = raw_df[~raw_df["year"].isin([2020,2021])].copy()
    raw_f["weekday_num"] = pd.to_datetime(raw_f["date"]).dt.dayofweek
    raw_f["month"]       = pd.to_datetime(raw_f["date"]).dt.month
    pivot = raw_f.pivot_table(
        values="total_visitors", index="weekday_num", columns="month", aggfunc="mean"
    )
    pivot.index = [WD_FULL[i] for i in pivot.index]
    pivot.columns = [MON_NAMES[c] for c in pivot.columns]

    fig_hm = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale="Blues",
        text=np.round(pivot.values,0).astype(int),
        texttemplate="%{text}",
        hovertemplate="<b>%{y}</b>, %{x}<br>Avg: %{z:.0f} visitors<extra></extra>",
    ))
    fig_hm.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8"),
        height=330, margin=dict(t=10,b=10,l=0,r=0),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    # ── Year-over-year trend ────────────────────────────────────────────────
    st.markdown('<div class="sec">Year-over-Year Monthly Trend</div>',
                unsafe_allow_html=True)

    years_avail = sorted(ym_df["year"].unique())
    selected_years = st.multiselect(
        "Select years to compare",
        options=years_avail,
        default=[y for y in [2022,2023,2024,2025] if y in years_avail],
    )

    yr_colors = px.colors.qualitative.Set2
    fig_yoy = go.Figure()
    for i, yr in enumerate(selected_years):
        yd = ym_df[ym_df["year"] == yr].sort_values("month")
        fig_yoy.add_trace(go.Scatter(
            x=yd["month"].map(MON_NAMES),
            y=yd["avg_visitors"],
            name=str(yr),
            mode="lines+markers",
            line=dict(color=yr_colors[i % len(yr_colors)], width=2.2),
            marker=dict(size=6),
        ))
    fig_yoy.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8"),
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="#1e3a5f", title="Avg daily visitors"),
        height=320, margin=dict(t=20,b=10,l=0,r=0),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig_yoy, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
#  CLIENT – PLAN MY VISIT
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "client":
    st.button("← Back to Home", on_click=nav, args=("home",))
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("# 🔍 Plan My Visit")
    st.markdown("*Tell us your preferences and we'll find your perfect day.*")

    # ── Preference inputs ─────────────────────────────────────────────────
    st.markdown('<div class="sec">Your Preferences</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        horizon = st.selectbox("📅 Planning window",
                               ["Next 7 days", "Next 14 days"], index=0)
    with c2:
        crowd_pref = st.selectbox("👥 Crowd preference",
            ["🟢 I prefer it quiet", "🟡 Doesn't matter", "🔴 I like lively days"])
    with c3:
        wx_pref = st.selectbox("☀️ Weather preference",
            ["☀️ Sunny preferred", "🌥️ Don't care", "🌧️ Rain is fine"])
    with c4:
        wd_options = ["Any day"] + WD_FULL
        wd_pref = st.selectbox("📆 Preferred weekday", wd_options, index=0)

    n_days = 7 if "7" in horizon else 14
    fc = build_forecast(n_days)

    # Filter weekday
    if wd_pref != "Any day":
        fc = fc[fc["weekday"] == wd_pref].copy()
        if fc.empty:
            st.warning(f"No {wd_pref} in the next {n_days} days. Showing all days instead.")
            fc = build_forecast(n_days)

    # Score
    def score(row):
        s = 100.0
        v = row["visitors"]
        if "quiet" in crowd_pref:
            s -= max(0, (v - 800) / 6)
        elif "lively" in crowd_pref:
            s -= max(0, (1100 - v) / 8)

        if "Sunny" in wx_pref and row["wx"] != "sunny":
            s -= 30
        elif "Rain is fine" not in wx_pref and row["wx"] in ["rainy","snowy"]:
            s -= 20
        return max(0, s)

    fc["score"] = fc.apply(score, axis=1)
    fc_ranked   = fc.sort_values("score", ascending=False).reset_index(drop=True)

    # ── Sunny preference warning ───────────────────────────────────────────
    sunny_requested = "Sunny" in wx_pref
    sunny_available = any(r["wx"] == "sunny" for _, r in fc.iterrows())
    if sunny_requested and not sunny_available:
        wx_counts = fc["wx"].value_counts().to_dict()
        wx_summary = " · ".join([f"{_wx_icon(k)} {k.title()} ({v}d)" for k,v in wx_counts.items()])
        st.markdown(f"""
        <div style="background:#1c1200; border:1px solid #854d0e; border-radius:12px;
                    padding:16px 20px; margin-bottom:16px;">
            <div style="color:#fbbf24; font-weight:700; font-size:1rem;">
                ☀️ No sunny days in the forecast window
            </div>
            <div style="color:#e2e8f0; font-size:.9rem; margin-top:6px;">
                Unfortunately the weather forecast shows no sunny days for your selected period.
                Here is what is available: {wx_summary}
            </div>
            <div style="color:#e2e8f0; font-size:.82rem; margin-top:4px;">
                Showing the best options based on your other preferences.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Top pick hero ──────────────────────────────────────────────────────
    top = fc_ranked.iloc[0]
    cl, bcls, btxt = crowd(top["visitors"])
    tmp_str = f"{top['temp_val']:.0f}°C" if top["temp_val"] is not None else top["tc"].title()

    st.markdown('<div class="sec">⭐ Our Best Recommendation for You</div>',
                unsafe_allow_html=True)

    h1, h2 = st.columns([3,1])
    with h1:
        st.markdown(f"""
        <div class="card" style="border:2px solid #0ea5e9; padding:28px 30px;">
            <div style="font-size:2rem; font-weight:800; color:#ffffff;">
                {top['weekday']}  ·  {top['date'].strftime('%d %B %Y')}
            </div>
            <div style="font-size:1rem; color:#e2e8f0; margin-top:10px;">
                {_wx_icon(top['wx'])} {top['wx'].title()} &nbsp;|&nbsp;
                {_tc_icon(top['tc'])} {tmp_str} &nbsp;|&nbsp;
                👥 ~{top['visitors']:,} visitors expected
            </div>
            <span class="badge {bcls}" style="margin-top:12px;">{btxt}</span>
        </div>
        """, unsafe_allow_html=True)

    with h2:
        gauge_color = "#4ade80" if cl=="quiet" else ("#fb923c" if cl=="moderate" else "#f87171")
        pct = min(100, int(top["visitors"] / 2000 * 100))
        st.markdown(f"""
        <div class="card" style="text-align:center; padding:20px;">
            <div style="font-size:2rem; font-weight:800; color:{gauge_color};">{top['visitors']:,}</div>
            <div style="font-size:.8rem; color:#ffffff; margin:6px 0 10px;">Expected visitors</div>
            <div style="background:#1e3a5f; border-radius:8px; height:12px; width:100%;">
                <div style="background:{gauge_color}; width:{pct}%; height:12px; border-radius:8px;"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:.7rem; color:#94a3b8; margin-top:4px;">
                <span>0</span><span>1,000</span><span>2,000</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── All ranked ─────────────────────────────────────────────────────────
    st.markdown('<div class="sec">All Days Ranked for You</div>', unsafe_allow_html=True)

    medals = ["🥇","🥈","🥉"] + [f"#{i}" for i in range(4, 20)]
    cols3  = st.columns(3)
    for i, (_, row) in enumerate(fc_ranked.iterrows()):
        cl2, bcls2, btxt2 = crowd(row["visitors"])
        tmp2 = f"{row['temp_val']:.0f}°C" if row["temp_val"] is not None else row["tc"].title()
        with cols3[i % 3]:
            st.markdown(f"""
            <div class="rec">
                <div class="rec-rank">{medals[i]}</div>
                <div class="rec-date" style="color:#ffffff;">{row['weekday'][:3]} · {row['date'].strftime('%d.%m.%Y')}</div>
                <div class="rec-detail" style="color:#e2e8f0;">
                    {_wx_icon(row['wx'])} {row['wx'].title()} &nbsp;
                    {_tc_icon(row['tc'])} {tmp2}
                </div>
                <div class="rec-detail" style="color:#e2e8f0;">👥 ~{row['visitors']:,} visitors</div>
                <span class="badge {bcls2}">{btxt2}</span>
            </div>
            """, unsafe_allow_html=True)

    # ── Visitor timeline ───────────────────────────────────────────────────
    st.markdown('<div class="sec">Visitor Forecast Overview</div>', unsafe_allow_html=True)
    try:
        all_fc = build_forecast(n_days)
        x_labels = [str(r["weekday_short"]) for _,r in all_fc.iterrows()]
        y_vals   = [int(v) for v in all_fc["visitors"].tolist()]
        best_y   = int(top["visitors"])
        best_wd  = str(top["weekday_short"])

        fig_ln = go.Figure()
        fig_ln.add_trace(go.Scatter(
            x=x_labels, y=y_vals,
            mode="lines+markers",
            line=dict(color="#0ea5e9", width=2.5),
            marker=dict(size=7, color="#38bdf8"),
            fill="tozeroy",
            fillcolor="rgba(14,165,233,0.07)",
            showlegend=False,
        ))
        fig_ln.add_trace(go.Scatter(
            x=[best_wd], y=[best_y],
            mode="markers",
            marker=dict(size=16, color="#4ade80"),
            name="Best day",
        ))
        fig_ln.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8"),
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="#1e3a5f", title="Expected visitors"),
            height=290, margin=dict(t=20,b=10,l=0,r=10),
        )
        st.plotly_chart(fig_ln, use_container_width=True)
    except Exception as e:
        st.error(f"Chart error: {e}")
        st.write("top keys:", dict(top))

    # ── Tips ───────────────────────────────────────────────────────────────
    st.markdown('<div class="sec">💡 Visitor Tips</div>', unsafe_allow_html=True)
    t1,t2,t3 = st.columns(3)
    t1.info("☀️ **Sunny days** tend to draw the most visitors — if you enjoy a lively atmosphere, pick a sunny forecast. For a quieter experience, cloudy days are your friend.")
    t2.info("📅 **Avoid weekends** in summer (Jul–Aug) and school holidays — these consistently see peak visitor numbers.")
    t3.info("🌧️ **Rainy days** are usually the quietest. Indoor thermal areas stay comfortable regardless of weather outside.")
