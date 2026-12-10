"""Targets, data loading and the time-based split."""
import numpy as np
import pandas as pd
from agentweather import pipeline
from agentweather.config import HORIZON_H
from agentweather.features.engineering import feature_columns

# target name -> (target column, column holding the value "now", kind)
TARGETS = {
    "temperature_c": ("target_temperature_c", "temperature_c", "regression"),
    "humidity_pct": ("target_humidity_pct", "humidity_pct", "regression"),
    "precip_mm": ("target_precip_mm", "precip_mm", "regression"),
    "rain_prob": ("target_rain", "precip_mm", "classification"),
    "uv_index": ("target_uv_index", "uv_index", "regression"),
    "wind_speed_kmh": ("target_wind_speed_kmh", "wind_speed_kmh", "regression"),
    "wind_u": ("target_wind_u", "wind_u", "regression"),
    "wind_v": ("target_wind_v", "wind_v", "regression"),
    "aqi": ("target_aqi", "aqi", "regression"),
}
CLIPS = {"temperature_c": (None, None), "humidity_pct": (0, 100), "precip_mm": (0, None),
         "rain_prob": (0, 1), "uv_index": (0, None), "wind_speed_kmh": (0, None),
         "wind_u": (None, None), "wind_v": (None, None), "aqi": (0, 500)}
VAL_FRACTION = 0.15


def clip(target, values):
    lo, hi = CLIPS[target]
    if lo is None and hi is None:
        return np.asarray(values, dtype=float)
    return np.clip(np.asarray(values, dtype=float), lo, hi)


def _indexed(df):
    if "timestamp" in df.columns:
        df = df.set_index("timestamp")
    df.index = pd.to_datetime(df.index, utc=True)
    return df.sort_index()


def load_features(source="local", days=730):
    """source: 'local' (data/*.parquet), 'hopsworks' (Feature Store) or 'api' (rebuild, for Colab/CI)."""
    if source == "api":
        end = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
        raw = pipeline.collect_history(end - pd.Timedelta(days=days), end)
        return _indexed(pipeline.process(raw))
    if source == "local":
        from agentweather.store.local_store import LocalStore as Store
    else:
        from agentweather.store.hopsworks_store import HopsworksStore as Store
    df = Store().read("weather_features")
    if df.empty:
        raise RuntimeError(f"No weather_features found in the {source} store; run scripts/backfill.py first")
    return _indexed(df)


def time_split(df, val_fraction=VAL_FRACTION, horizon=HORIZON_H):
    """Oldest rows train, newest validate. The `horizon` rows before the boundary are dropped from
    training, because their targets fall inside the validation period."""
    labelled = df[df["target_aqi"].notna() & df["target_temperature_c"].notna()]
    cut = int(len(labelled) * (1 - val_fraction))
    val = labelled.iloc[cut:]
    train = labelled.iloc[:cut - horizon]
    return train, val


def model_columns(df):
    return [c for c in feature_columns(df) if pd.api.types.is_numeric_dtype(df[c])]
