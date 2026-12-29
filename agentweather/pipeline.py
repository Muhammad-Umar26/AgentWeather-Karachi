"""Shared feature pipeline used by both the hourly job and the historical backfill."""
import logging
import pandas as pd
from agentweather.features.aqi_calc import aqi_series, nowcast
from agentweather.features.engineering import build_features
from agentweather.features.fusion import combine_raw, fuse
from agentweather.features.impute import add_wind_components, impute
from agentweather.sources import aqicn, openmeteo, openweather

log = logging.getLogger("pipeline")
WARMUP_H = 24  # first rows lack a full 24h lookback
_WEATHER = ["temperature_c", "humidity_pct", "precip_mm", "wind_speed_kmh", "wind_dir_deg"]
_AIR = ["aqi", "pm2_5", "pm10", "o3", "no2", "so2", "co"]
RAW_COLUMNS = ([f"openmeteo__{c}" for c in _WEATHER + ["uv_index"] + _AIR]
               + [f"openweather__{c}" for c in _WEATHER + _AIR] + ["aqicn__aqi"])


def _try(name, fn, *args):
    """A failing source must not stop the pipeline; fusion falls back to the next one."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        log.warning("source %s failed: %s", name, e)
        return None


def smooth_openweather_aqi(raw):
    """Replace the single-hour OpenWeather AQI with the EPA averaged one."""
    pollutants = ["pm2_5", "pm10", "o3", "no2", "so2", "co"]
    cols = [f"openweather__{p}" for p in pollutants]
    if raw.empty or not set(cols) <= set(raw.columns):
        return raw
    hours = pd.date_range(raw.index.min(), raw.index.max(), freq="h", name="timestamp")
    out = raw.reindex(hours)
    data = out[cols].astype(float)
    data.columns = pollutants
    # without a PM2.5 average the other pollutants alone would understate the AQI, so leave the hour
    # empty and let fusion use the next source
    out["openweather__aqi"] = aqi_series(data).where(nowcast(data["pm2_5"]).notna())
    return out


def process(raw):
    """raw per-source columns -> fused -> imputed -> features/targets. Drops the warm-up rows."""
    fused = fuse(raw)
    fused = add_wind_components(fused)
    imputed = impute(fused)
    feats = build_features(imputed)
    return feats.iloc[WARMUP_H:]


def collect_recent(past_days=5):
    """Raw data for the hourly job: Open-Meteo history window + live OpenWeather / AQICN."""
    om = _try("openmeteo", openmeteo.fetch_recent, past_days)
    if om is None:
        raise RuntimeError("Open-Meteo (primary source) unavailable")
    start = om.index.min()
    ow_hist = _try("openweather-history", openweather.fetch_pollution_history, start, pd.Timestamp.now(tz="UTC"))
    ow_now = _try("openweather-current", openweather.fetch_current)
    aq = _try("aqicn", aqicn.fetch_current)
    return smooth_openweather_aqi(combine_raw(om, ow_hist, ow_now, aq))


def days_to_fetch(store, now=None):
    """How far back the hourly job must look to close any gap left by missed runs."""
    now = now or pd.Timestamp.now(tz="UTC")
    last = []
    for table in ("raw_observations", "weather_features"):
        df = store.read(table, columns=["timestamp"])
        if not df.empty:
            last.append(pd.to_datetime(df["timestamp"], utc=True).max())
    if not last:
        return 5
    gap = (now - min(last)).total_seconds() / 86400
    return int(min(max(gap + 2, 5), 90))


def collect_history(start, end):
    om = openmeteo.fetch_history(start, end)
    ow = _try("openweather-history", openweather.fetch_pollution_history, start,
              pd.Timestamp(end) + pd.Timedelta(days=1))
    return smooth_openweather_aqi(combine_raw(om, ow))


def save(store, raw, feats):
    store.upsert("raw_observations", raw.reindex(columns=RAW_COLUMNS).astype("float64").reset_index())
    return store.upsert("weather_features", feats.reset_index())
