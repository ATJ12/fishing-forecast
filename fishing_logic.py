from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class Weights:
    wind: float = 0.35
    temp: float = 0.25
    cloud: float = 0.20
    precip: float = 0.20
    dawn_dusk_bonus_pts: float = 7.0  # points added if within window
    heavy_rain_penalty_pts: float = 10.0  # points subtracted if precip > threshold
    heavy_rain_mm_per_hr: float = 3.0
    dawn_dusk_window_minutes: int = 90


def triangular_score(x: float, peak: float, span: float) -> float:
    """
    Triangular membership score in [0,1] with peak at `peak` and linear drop to 0 at `peak±span`.
    """
    return max(0.0, 1.0 - abs(x - peak) / span)


def wind_score_ms(windspeed_ms: float) -> float:
    """
    Score wind in m/s. Ideal <=4, decent <=8, poor >12.
    Returns [0,1].
    """
    if windspeed_ms <= 4:
        return 1.0
    if windspeed_ms <= 8:
        # linearly decay from 1 -> 0.6
        return 1.0 - (windspeed_ms - 4) * (0.4 / 4.0)
    if windspeed_ms <= 12:
        # linearly decay from 0.6 -> 0.3
        return 0.6 - (windspeed_ms - 8) * (0.3 / 4.0)
    # >12
    return 0.1


def temp_score_c(temp_c: float) -> float:
    """
    Peak around 22°C with a ±10°C comfort span.
    """
    return triangular_score(temp_c, peak=22.0, span=10.0)


def cloud_score_pct(cloud_pct: float) -> float:
    """
    Many anglers like light to moderate overcast. Peak at 60% cloud cover, ±60% span.
    """
    return triangular_score(cloud_pct, peak=60.0, span=60.0)


def precip_score_prob(pct_prob: float) -> float:
    """
    Inverse of precipitation probability. 0% -> 1.0, 100% -> 0.0
    """
    return max(0.0, min(1.0, 1.0 - pct_prob / 100.0))


def within_dawn_dusk(ts: pd.Timestamp, sunrise: pd.Timestamp, sunset: pd.Timestamp, window_minutes: int) -> bool:
    window = timedelta(minutes=window_minutes)
    return (abs(ts - sunrise) <= window) or (abs(ts - sunset) <= window)


def score_dataframe(
    df_hourly: pd.DataFrame,
    sunrise_by_date: Dict[str, pd.Timestamp],
    sunset_by_date: Dict[str, pd.Timestamp],
    weights: Weights = Weights(),
) -> pd.DataFrame:
    """
    Expects df_hourly columns: ['time','temperature_2m','windspeed_10m','cloudcover','precipitation_probability','precipitation','timezone']
    time must be timezone-aware pandas.Timestamp.
    """
    df = df_hourly.copy()

    # Component scores in [0,1]
    df["wind_s"] = df["windspeed_10m"].apply(wind_score_ms)
    df["temp_s"] = df["temperature_2m"].apply(temp_score_c)
    df["cloud_s"] = df["cloudcover"].apply(cloud_score_pct)
    df["precip_s"] = df["precipitation_probability"].apply(precip_score_prob)

    # Base weighted score (0..100)
    df["score"] = 100.0 * (
        weights.wind * df["wind_s"]
        + weights.temp * df["temp_s"]
        + weights.cloud * df["cloud_s"]
        + weights.precip * df["precip_s"]
    )

    # Dawn/dusk bonus and heavy rain penalty
    dawn_dusk_flags = []
    for i, row in df.iterrows():
        dkey = row["time"].date().isoformat()
        sunrise = sunrise_by_date.get(dkey)
        sunset = sunset_by_date.get(dkey)
        is_bonus = False
        if isinstance(sunrise, pd.Timestamp) and isinstance(sunset, pd.Timestamp):
            is_bonus = within_dawn_dusk(row["time"], sunrise, sunset, weights.dawn_dusk_window_minutes)
        dawn_dusk_flags.append(is_bonus)

    df["dawn_dusk"] = dawn_dusk_flags
    df.loc[df["dawn_dusk"], "score"] += weights.dawn_dusk_bonus_pts

    df["heavy_rain"] = df["precipitation"] > weights.heavy_rain_mm_per_hr
    df.loc[df["heavy_rain"], "score"] -= weights.heavy_rain_penalty_pts

    # Clamp to [0,100]
    df["score"] = df["score"].clip(lower=0, upper=100)

    # Labels
    bins = [-1, 55, 75, 101]
    labels = ["Poor", "Good", "Excellent"]
    df["rating"] = pd.cut(df["score"], bins=bins, labels=labels, include_lowest=True)

    return df


def daily_summary(scored_df: pd.DataFrame, top_k_hours: int = 3) -> pd.DataFrame:
    """
    Aggregate daily by taking the mean of the top K hours per day.
    """
    df = scored_df.copy()
    df["date"] = df["time"].dt.date.astype(str)
    parts = []
    for date, group in df.groupby("date"):
        top = group.sort_values("score", ascending=False).head(top_k_hours)
        parts.append({
            "date": date,
            "daily_best_avg": round(top["score"].mean(), 1),
            "best_hour": top.iloc[0]["time"],
            "best_hour_score": round(top.iloc[0]["score"], 1),
            "best_hour_rating": str(top.iloc[0]["rating"]),
        })
    return pd.DataFrame(parts).sort_values("date")
