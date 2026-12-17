import calendar
import datetime as dt
import json
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core

st.set_page_config(page_title="SolarCast · Solar Radiation Prediction", page_icon="☀️", layout="wide")

SUN, BLUE, MUTED, GREEN = "#FBBF24", "#38BDF8", "#94A3B8", "#34D399"
LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=48, b=10),
              font=dict(color="#E5ECF6"), legend=dict(orientation="h", y=-0.2))
UNIT = "W/m²"

st.markdown(
    """
<style>
.block-container { padding-top: 2rem; max-width: 1300px; }
.hero { background: radial-gradient(700px 260px at 100% -40%, #FBBF2440, transparent),
        radial-gradient(900px 260px at 0% -30%, #38BDF826, transparent), linear-gradient(135deg, #17223A, #101827 70%);
        border: 1px solid #24324F; border-radius: 20px; padding: 30px 34px; margin-bottom: 18px; }
.hero h1 { margin: 0 0 6px; font-size: 2.1rem; letter-spacing: -0.02em; }
.hero p { color: #94A3B8; margin: 0; max-width: 800px; font-size: 1.02rem; }
.pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .75rem; font-weight: 600;
        border: 1px solid #24324F; color: #94A3B8; margin: 12px 6px 0 0; }
.card { background: #17223A; border: 1px solid #24324F; border-radius: 16px; padding: 16px 18px; height: 100%; }
.card .k { color: #94A3B8; font-size: .75rem; text-transform: uppercase; letter-spacing: .08em; }
.card .v { font-size: 1.8rem; font-weight: 700; margin-top: 2px; }
.card .s { color: #94A3B8; font-size: .82rem; }
.tip { background: #2A2412; border: 1px solid #4A3F1C; border-left: 4px solid #FBBF24; border-radius: 12px;
       padding: 12px 16px; margin: 6px 0 4px; }
.muted { color: #94A3B8; }
</style>
""",
    unsafe_allow_html=True,
)


def card(label, value, sub="", color=None):
    style = f"color:{color}" if color else ""
    st.markdown(f"<div class='card'><div class='k'>{label}</div><div class='v' style='{style}'>{value}</div>"
                f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)


def chart(fig, **kw):
    fig.update_layout(**{**LAYOUT, **kw})
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


@st.cache_resource(show_spinner="Training the model on a year of station data (a few seconds, once)…")
def setup():
    data = core.load_data()
    return data, core.SolarModel.fit(data)


@st.cache_data
def year_grid(_model):
    days = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    times = [d + pd.Timedelta(minutes=30 * i) for d in days for i in range(48)]
    p = _model.predict(times)
    p["date"], p["hour"] = p["time"].dt.date, p["time"].dt.hour + p["time"].dt.minute / 60
    return p


def metrics():
    with open(os.path.join(core.HERE, "docs", "metrics.json")) as f:
        return json.load(f)


data, model = setup()

with st.sidebar:
    st.markdown("## ☀️ SolarCast")
    st.caption("Expected solar radiation for Mardan, Pakistan, learned from a year of weather-station readings.")
    st.divider()
    date = st.date_input("Date", dt.date.today(), help="Any date works: the model learns the yearly pattern.")
    time = st.slider("Time of day", dt.time(0, 0), dt.time(23, 45), dt.time(12, 0), step=dt.timedelta(minutes=15),
                     format="HH:mm")
    window = st.select_slider("Best-window length", [1, 2, 3, 4, 5, 6], 3, format_func=lambda h: f"{h} h",
                              help="Find the hours with the most sun, e.g. to schedule solar-powered work.")
    st.divider()
    st.caption(f"Station data: {data['time'].min():%d %b %Y} – {data['time'].max():%d %b %Y} · "
               f"{len(data):,} readings")
    st.caption("Built by Muhammad Naeem Akhtar · [GitHub](https://github.com/naeemakhtartheai/solar-radiation-prediction)")

st.markdown(
    """<div class="hero"><h1>When will the sun deliver?</h1>
<p>SolarCast predicts solar radiation in Mardan for any date and time of day, shows the whole day's curve with a likely
range, and finds the best hours for solar power. Pick a date and time in the sidebar.</p>
<span class="pill">🌳 Gradient-boosted trees + sun angle</span><span class="pill">📊 Tested on held-out weeks</span>
<span class="pill">⚡ Trains in seconds, no stored model files</span></div>""",
    unsafe_allow_html=True,
)

curve = model.day(date)
summary = core.day_summary(curve)
when = pd.Timestamp.combine(date, time)
now = model.at(when)
w0, w1 = core.best_window(curve, window)
yearly_peak = float(year_grid(model)["radiation"].max())

# ---------------------------------------------------------------- headline numbers
a, b, c, d = st.columns(4)
with a:
    card(f"At {time:%H:%M}", f"{now['radiation']:,.0f}", f"{UNIT} · likely {now['low']:,.0f}–{now['high']:,.0f}",
         SUN if now["radiation"] > core.DAYLIGHT else MUTED)
with b:
    card("Peak of the day", f"{summary['peak']:,.0f}", f"{UNIT} around {summary['peak_time']:%H:%M}")
with c:
    sun = f"{summary['first']:%H:%M} – {summary['last']:%H:%M}" if summary["first"] is not None else "none"
    card("Useful sunlight", f"{summary['daylight_hours']} h", sun)
with d:
    card("Day strength", f"{summary['peak'] / yearly_peak:.0%}", "of the strongest day of the year", GREEN)

st.markdown(
    f"<div class='tip'>☀️ <b>Best {window}-hour window on {date:%a %d %b}:</b> {w0:%H:%M} – {w1:%H:%M}. "
    f"<span class='muted'>Schedule solar charging, drying or pumping then.</span></div>",
    unsafe_allow_html=True)

# ---------------------------------------------------------------- day curve
fig = go.Figure()
fig.add_trace(go.Scatter(x=curve["time"], y=curve["high"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=curve["time"], y=curve["low"], fill="tonexty", fillcolor="#FBBF2433", line=dict(width=0),
                         name="Likely range (about 6 in 10 readings fall inside)"))
fig.add_trace(go.Scatter(x=curve["time"], y=curve["radiation"], name="Predicted", line=dict(color=SUN, width=3)))
fig.add_vrect(x0=w0, x1=w1, fillcolor=GREEN, opacity=0.08, line_width=0, annotation_text="best window",
              annotation_position="top left")
measured = data[data["time"].dt.date == date]
if len(measured):
    fig.add_trace(go.Scatter(x=measured["time"], y=measured["Radiation"], mode="markers", name="Measured that day",
                             marker=dict(color=BLUE, size=6)))
fig.add_trace(go.Scatter(x=[when], y=[now["radiation"]], mode="markers", name=f"{time:%H:%M}",
                         marker=dict(color="#fff", size=13, line=dict(color=SUN, width=3))))
chart(fig, title=f"Solar radiation through {date:%A %d %B %Y}", height=420, yaxis_title=UNIT,
      xaxis=dict(tickformat="%H:%M"))
if len(measured):
    st.caption(f"Blue dots are real station readings from this date ({len(measured)} readings).")

st.download_button("⬇️ Download this day's predictions (CSV)",
                   curve.rename(columns={"radiation": f"radiation_{UNIT}"}).to_csv(index=False),
                   f"solarcast_{date}.csv", "text/csv")

t_year, t_cmp, t_model, t_data = st.tabs(["🗓️ Year at a glance", "🔀 Compare dates", "🧠 Model & findings",
                                          "🗂️ Station data"])

with t_year:
    g = year_grid(model)
    pivot = g.pivot_table(index="hour", columns="date", values="radiation")
    fig = px.imshow(pivot, aspect="auto", origin="lower", labels=dict(color=UNIT, x="", y="Hour of day"),
                    color_continuous_scale=["#101827", "#1E3A5F", "#F59E0B", "#FDE68A"])
    chart(fig, title="Predicted radiation for every day and hour of the year", height=420,
          yaxis=dict(tickvals=[0, 6, 12, 18, 24]))
    monthly = (g.assign(month=g["time"].dt.month) .groupby("month")["radiation"].sum() * 0.5 /
               g.assign(month=g["time"].dt.month).groupby("month")["date"].nunique())
    mdf = pd.DataFrame({"Month": [calendar.month_abbr[i] for i in monthly.index],
                        "Daily total": monthly.values})
    fig = px.bar(mdf, x="Month", y="Daily total", color="Daily total",
                 color_continuous_scale=["#1E3A5F", SUN])
    chart(fig, title=f"Average daily total by month ({UNIT}·hours)", height=320, coloraxis_showscale=False,
          xaxis_title=None)
    best, worst = mdf.loc[mdf["Daily total"].idxmax()], mdf.loc[mdf["Daily total"].idxmin()]
    st.info(f"**{best['Month']}** gets about **{best['Daily total'] / worst['Daily total']:.1f}×** the daily solar "
            f"energy of **{worst['Month']}**.", icon="📅")

with t_cmp:
    default = [date, date.replace(month=6, day=21), date.replace(month=12, day=21)]
    picks = st.multiselect("Dates to compare", options=sorted(set(default)), default=sorted(set(default)),
                           format_func=lambda x: x.strftime("%d %b %Y"))
    extra = st.date_input("Add another date", value=None, key="extra")
    if extra and extra not in picks:
        picks.append(extra)
    fig = go.Figure()
    rows = []
    for i, p in enumerate(picks):
        cv = model.day(p)
        s = core.day_summary(cv)
        fig.add_trace(go.Scatter(x=cv["time"].dt.hour + cv["time"].dt.minute / 60, y=cv["radiation"],
                                 name=p.strftime("%d %b %Y"), line=dict(width=2.5)))
        rows.append({"Date": p.strftime("%a %d %b %Y"), f"Peak ({UNIT})": round(s["peak"]),
                     "Peak time": f"{s['peak_time']:%H:%M}", "Useful sunlight (h)": s["daylight_hours"]})
    chart(fig, title="Daily curves side by side", height=380, xaxis_title="Hour of day", yaxis_title=UNIT,
          colorway=[SUN, BLUE, "#A78BFA", GREEN, "#F87171"])
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

with t_model:
    m = metrics()
    w, dd = m["weeks"], m["days"]
    l, r = st.columns([3, 2])
    with l:
        st.markdown(f"""
**How it predicts.** Gradient-boosted trees (scikit-learn) learn how radiation depends on the **sun's elevation
angle** over Mardan (computed from latitude, date and time), the **time of day** and the **time of year**, using
{len(data):,} station readings. Each prediction is averaged over the surrounding ±{core.SEASON_DAYS} days, so the
model follows the seasonal pattern instead of memorising single days. Two extra models learn the 5th and 95th
percentiles, which give the shaded *likely range*.

**How it was tested.** Every 5th week ({w['test_days']} days, {w['test_rows']:,} readings, spread over the year)
was held out from training. On those unseen weeks the average error is **{w['solarcast']['mae']} {UNIT}**
(R² {w['solarcast']['r2']}), against {w['baseline']['mae']} for always guessing the average. About
{w['range_coverage']:.0%} of the held-out readings fall inside the likely range. Holding out single days instead
gives an error of {dd['solarcast']['mae']} (R² {dd['solarcast']['r2']}).

**A finding worth knowing.** The station's weather columns (temperature, pressure, humidity, wind) predict
almost nothing here: R² {w['weather_only']['r2']}, no better than guessing the average. Adding them to time and
season makes results *worse* (error {w['time_season_weather']['mae']} vs {w['time_season']['mae']}). Their values
also don't follow the day (temperature barely changes between night and noon), which suggests they don't line up
with the timestamps. The original version of this project relied on them, so SolarCast doesn't.
""")
    with r:
        comp = pd.DataFrame({
            "Inputs": ["Guess the average", "Weather columns only", "Time + season + weather", "SolarCast"],
            "Average error": [w["baseline"]["mae"], w["weather_only"]["mae"], w["time_season_weather"]["mae"],
                              w["solarcast"]["mae"]]})
        fig = px.bar(comp, x="Average error", y="Inputs", orientation="h", text="Average error",
                     color="Inputs", color_discrete_sequence=[MUTED, MUTED, BLUE, SUN])
        chart(fig, title=f"Error on held-out weeks ({UNIT}, lower is better)", height=320, showlegend=False,
              yaxis_title=None)
    st.warning("**Limitations.** The model learns the *typical* pattern for a date and time. It can't see clouds, dust "
               "or rain on a specific day, so treat it as an expected value, not a weather forecast. It covers one "
               "station in Mardan and one year of data. Units are as recorded by the station (most likely W/m²). "
               "The station's yearly pattern is unusual (winter months come out about as strong as June, and some days "
               "dip at midday), so check the source data's quality before relying on absolute values.",
               icon="⚖️")

with t_data:
    st.caption("Raw station readings used for training (Radiation and time). Weather columns are shown as recorded.")
    show = data[["time", "Radiation"] + core.WEATHER]
    st.dataframe(show, hide_index=True, width="stretch", height=380)
    fig = px.scatter(data.sample(min(3000, len(data)), random_state=0), x="hour", y="Radiation", color="Temperature",
                     opacity=0.6, color_continuous_scale=["#1E3A5F", BLUE, SUN])
    chart(fig, title="Every reading by hour of day (colour = recorded temperature)", height=360,
          xaxis_title="Hour of day", yaxis_title=UNIT)
