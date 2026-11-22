"""Documented imputation strategy.

Source fall-back already happened in fusion (a gap in the primary source is filled from the
next source in priority order). For what is still missing:
  1. gaps of <= MAX_INTERP_GAP_H hours: time-based linear interpolation
  2. otherwise: the value from the same hour on the previous day
  3. otherwise: mean of the same hour-of-day over the previous 14 days
Every filled value is flagged in imputed_<metric> (1 = imputed). Wind direction is never
interpolated as an angle: speed and direction become u/v components first.
"""
import numpy as np
import pandas as pd
from agentweather.config import BASE_METRICS, MAX_INTERP_GAP_H

CLIPS = {"humidity_pct": (0, 100), "precip_mm": (0, None), "uv_index": (0, None),
         "wind_speed_kmh": (0, None), "aqi": (0, 500)}


def add_wind_components(df):
    """Meteorological convention: direction is where the wind blows FROM."""
    rad = np.deg2rad(df["wind_dir_deg"])
    df["wind_u"] = -df["wind_speed_kmh"] * np.sin(rad)
    df["wind_v"] = -df["wind_speed_kmh"] * np.cos(rad)
    return df


def wind_direction(u, v):
    return (np.degrees(np.arctan2(u, v)) + 180.0) % 360.0


def impute(df, metrics=BASE_METRICS, max_gap=MAX_INTERP_GAP_H):
    df = df.copy()
    for m in metrics:
        s = df[m]
        missing = s.isna()
        filled = s.interpolate(method="time", limit=max_gap, limit_area="inside")
        filled = filled.fillna(s.shift(24))
        hod_mean = (filled.groupby(filled.index.hour)
                    .transform(lambda x: x.rolling(14, min_periods=1).mean().shift(1)))
        filled = filled.fillna(hod_mean)
        lo, hi = CLIPS.get(m, (None, None))
        if lo is not None or hi is not None:
            filled = filled.clip(lower=lo, upper=hi)
        df[m] = filled
        df[f"imputed_{m}"] = (missing & filled.notna()).astype(int)
    df["wind_dir_deg"] = wind_direction(df["wind_u"], df["wind_v"])
    return df
