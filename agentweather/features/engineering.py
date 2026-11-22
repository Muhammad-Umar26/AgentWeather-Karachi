"""Time-based and derived features, and 24h-ahead targets.

Row at time t holds features known at t. target_<m> = value of m at t+24h. The newest 24 rows
have no target yet and are used for forecasting only (row t-23 predicts t+1 ... row t predicts t+24).
"""
import numpy as np
import pandas as pd
from agentweather.config import BASE_METRICS, HORIZON_H, RAIN_THRESHOLD_MM

LAGS = [1, 3, 6, 24]
DELTAS = [1, 3, 24]
WINDOWS = [3, 6, 24]
TARGET_METRICS = ["temperature_c", "humidity_pct", "precip_mm", "uv_index",
                  "wind_speed_kmh", "wind_u", "wind_v", "aqi"]


def add_time_features(df):
    ts = df.index.tz_convert("Asia/Karachi")  # local time drives the daily cycle
    df["hour"] = ts.hour
    df["dayofweek"] = ts.dayofweek
    df["month"] = ts.month
    df["dayofyear"] = ts.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * ts.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * ts.hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * ts.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * ts.dayofyear / 365.25)
    return df


def build_features(df):
    """df: imputed hourly frame. Returns frame with features + targets (no rows dropped)."""
    out = df.copy()
    new = {}
    for m in BASE_METRICS:
        s = df[m]
        for k in LAGS:
            new[f"{m}_lag{k}"] = s.shift(k)
        for k in DELTAS:
            new[f"{m}_diff{k}"] = s - s.shift(k)
        for w in WINDOWS:
            new[f"{m}_mean{w}"] = s.rolling(w).mean()
            new[f"{m}_std{w}"] = s.rolling(w).std()
    new["precip_sum24"] = df["precip_mm"].rolling(24).sum()
    out = pd.concat([out, pd.DataFrame(new, index=df.index)], axis=1)
    out = add_time_features(out)
    for m in TARGET_METRICS:
        out[f"target_{m}"] = df[m].shift(-HORIZON_H)
    out["target_rain"] = (out["target_precip_mm"] >= RAIN_THRESHOLD_MM).astype(float)
    out.loc[out["target_precip_mm"].isna(), "target_rain"] = np.nan
    return out


def feature_columns(df):
    """Model input columns: everything except targets, source labels and the raw direction angle."""
    return [c for c in df.columns
            if not c.startswith(("target_", "source_")) and c != "wind_dir_deg"]
