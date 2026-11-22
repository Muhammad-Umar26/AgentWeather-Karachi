"""Shared feature pipeline used by both the hourly job and the historical backfill."""
import logging
import pandas as pd
from agentweather.features.engineering import build_features
from agentweather.features.fusion import combine_raw, fuse
from agentweather.features.impute import add_wind_components, impute
from agentweather.sources import aqicn, openmeteo, openweather

log = logging.getLogger("pipeline")
WARMUP_H = 24  # first rows lack a full 24h lookback


def _try(name, fn, *args):
    """A failing source must not stop the pipeline; fusion falls back to the next one."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        log.warning("source %s failed: %s", name, e)
        return None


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
    return combine_raw(om, ow_hist, ow_now, aq)


def collect_history(start, end):
    om = openmeteo.fetch_history(start, end)
    ow = _try("openweather-history", openweather.fetch_pollution_history, start,
              pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))
    return combine_raw(om, ow)


def save(store, raw, feats):
    store.upsert("raw_observations", raw.reset_index())
    return store.upsert("weather_features", feats.reset_index())
