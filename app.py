import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st

from fishing_logic import Weights, score_dataframe, daily_summary


st.set_page_config(page_title="Fishing Forecast", page_icon="🎣", layout="wide")
st.title("🎣 Fishing Forecast App")
st.markdown("Predict fishing conditions for the next 3 days using local weather. Data: Open-Meteo (no API key needed).")


@st.cache_data(show_spinner=False)
def geocode_place(query: str):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": query, "count": 1, "language": "en", "format": "json"}
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    if not data.get("results"):
        return None
    res = data["results"][0]
    return {
        "name": res.get("name"),
        "country": res.get("country"),
        "lat": res["latitude"],
        "lon": res["longitude"],
    }


@st.cache_data(show_spinner=False)
def fetch_forecast(lat: float, lon: float, days: int = 3):
    base_url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join([
            "temperature_2m",
            "windspeed_10m",
            "cloudcover",
            "precipitation_probability",
            "precipitation",
            "pressure_msl",
        ]),
        "daily": ",".join(["sunrise", "sunset"]),
        "forecast_days": days,
        "timezone": "auto",
    }
    r = requests.get(base_url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    return data


def to_dataframe(api_json: dict) -> tuple[pd.DataFrame, dict, dict, str]:
    tz = api_json.get("timezone", "UTC")
    hourly = api_json["hourly"]

    # Convert hourly times to timezone-aware
    times = pd.to_datetime(hourly["time"]).tz_localize("UTC").tz_convert(tz)

    df = pd.DataFrame({
        "time": times,
        "temperature_2m": hourly.get("temperature_2m"),
        "windspeed_10m": hourly.get("windspeed_10m"),
        "cloudcover": hourly.get("cloudcover"),
        "precipitation_probability": hourly.get("precipitation_probability"),
        "precipitation": hourly.get("precipitation"),
    })
    df["timezone"] = tz

    # Convert daily sunrise/sunset to timezone-aware
    sunrise_list = pd.to_datetime(api_json["daily"]["sunrise"]).tz_localize("UTC").tz_convert(tz)
    sunset_list = pd.to_datetime(api_json["daily"]["sunset"]).tz_localize("UTC").tz_convert(tz)

    dates = [ts.date().isoformat() for ts in sunrise_list]
    sunrise_by_date = {d: s for d, s in zip(dates, sunrise_list)}
    sunset_by_date = {d: s for d, s in zip(dates, sunset_list)}

    return df, sunrise_by_date, sunset_by_date, tz



with st.sidebar:
    st.header("Settings")
    location_query = st.text_input("Location", value="Tunis, Tunisia", placeholder="City or spot (e.g., Sidi Raïs)")
    days = st.slider("Days ahead", min_value=1, max_value=5, value=3, help="Forecast horizon")
    st.caption("Weights (advanced)")
    w_wind = st.slider("Wind weight", 0.0, 1.0, 0.35, 0.05)
    w_temp = st.slider("Temp weight", 0.0, 1.0, 0.25, 0.05)
    w_cloud = st.slider("Cloud weight", 0.0, 1.0, 0.20, 0.05)
    w_prec = st.slider("Precip weight", 0.0, 1.0, 0.20, 0.05)
    bonus = st.slider("Dawn/Dusk bonus (pts)", 0.0, 15.0, 7.0, 0.5)
    penalty = st.slider("Heavy rain penalty (pts)", 0.0, 20.0, 10.0, 0.5)
    rr_threshold = st.slider("Heavy rain threshold (mm/h)", 0.0, 10.0, 3.0, 0.1)
    dd_window = st.slider("Dawn/Dusk window (min)", 0, 180, 90, 5)

    if st.button("Get Forecast", type="primary"):
        st.session_state["run"] = True

run = st.session_state.get("run", False)

if run:
    with st.spinner("Geocoding and fetching weather..."):
        geo = geocode_place(location_query)
        if not geo:
            st.error("Location not found. Try a nearby city or different spelling.")
            st.stop()

        data = fetch_forecast(geo["lat"], geo["lon"], days=days)
        df, sunrise_by_date, sunset_by_date, tz = to_dataframe(data)

        weights = Weights(
            wind=w_wind, temp=w_temp, cloud=w_cloud, precip=w_prec,
            dawn_dusk_bonus_pts=bonus, heavy_rain_penalty_pts=penalty,
            heavy_rain_mm_per_hr=rr_threshold, dawn_dusk_window_minutes=dd_window
        )
        scored = score_dataframe(df, sunrise_by_date, sunset_by_date, weights=weights)
        daily = daily_summary(scored, top_k_hours=3)

    st.subheader(f"📍 {geo['name']}, {geo['country']} — Timezone: {scored['timezone'].iloc[0]}")
    st.map(pd.DataFrame([{"lat": geo["lat"], "lon": geo["lon"]}]), zoom=9)

    st.subheader("Hourly Forecast & Fishing Score")
    st.dataframe(
        scored[["time","temperature_2m","windspeed_10m","cloudcover","precipitation_probability","precipitation","score","rating","dawn_dusk","heavy_rain"]]
        .rename(columns={
            "time": "Local Time",
            "temperature_2m": "Temp °C",
            "windspeed_10m": "Wind m/s",
            "cloudcover": "Cloud %",
            "precipitation_probability": "Rain prob %",
            "precipitation": "Rain mm",
            "score": "Fishing Score",
            "rating": "Rating",
            "dawn_dusk": "Dawn/Dusk",
            "heavy_rain": "Heavy rain",
        })
    )

    st.subheader("📈 Score Over Time")
    st.line_chart(scored.set_index("time")["score"])

    st.subheader("🏆 Top Upcoming Hours")
    top_hours = scored.sort_values("score", ascending=False).head(6)
    st.table(top_hours[["time","score","rating","temperature_2m","windspeed_10m","cloudcover","precipitation_probability"]]
             .rename(columns={
                 "time": "Local Time", "score": "Score", "rating": "Rating",
                 "temperature_2m": "Temp °C", "windspeed_10m": "Wind m/s",
                 "cloudcover": "Cloud %", "precipitation_probability": "Rain prob %"
             }))

    st.subheader("📅 Daily Summary (best 3 hours per day)")
    st.dataframe(daily)

    st.caption("Heuristic model — tune weights in the sidebar. Future step: learn from your catch logs to personalize the model.")
else:
    st.info("Set your location and click **Get Forecast** to start.")
