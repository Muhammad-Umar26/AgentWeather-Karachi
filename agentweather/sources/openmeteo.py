"""Open-Meteo (no API key): weather + UV + air quality, with hourly history."""
import pandas as pd
from agentweather.config import LAT, LON
from agentweather.sources.http import get_json

WX = "temperature_2m,relative_humidity_2m,precipitation,uv_index,wind_speed_10m,wind_direction_10m"
WX_MAP = {"temperature_2m": "temperature_c", "relative_humidity_2m": "humidity_pct",
          "precipitation": "precip_mm", "uv_index": "uv_index",
          "wind_speed_10m": "wind_speed_kmh", "wind_direction_10m": "wind_dir_deg"}
AQ = "us_aqi,pm2_5,pm10,ozone,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide"
AQ_MAP = {"us_aqi": "aqi", "pm2_5": "pm2_5", "pm10": "pm10", "ozone": "o3",
          "nitrogen_dioxide": "no2", "sulphur_dioxide": "so2", "carbon_monoxide": "co"}


def _frame(j, mapping):
    df = pd.DataFrame(j["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"), utc=True)
    df = df.set_index("timestamp").rename(columns=mapping)
    df.columns = [f"openmeteo__{c}" for c in df.columns]
    return df


def _chunks(start, end, days=90):
    s = pd.Timestamp(start).normalize()
    e = pd.Timestamp(end).normalize()
    while s <= e:
        yield s, min(s + pd.Timedelta(days=days - 1), e)
        s += pd.Timedelta(days=days)


def fetch_history(start, end):
    """Hourly history (UTC) for weather and air quality between two dates (inclusive)."""
    parts = []
    for s, e in _chunks(start, end):
        base = dict(latitude=LAT, longitude=LON, timezone="GMT",
                    start_date=s.strftime("%Y-%m-%d"), end_date=e.strftime("%Y-%m-%d"))
        wx = _frame(get_json("https://historical-forecast-api.open-meteo.com/v1/forecast",
                             {**base, "hourly": WX}), WX_MAP)
        aq = _frame(get_json("https://air-quality-api.open-meteo.com/v1/air-quality",
                             {**base, "hourly": AQ}), AQ_MAP)
        parts.append(wx.join(aq, how="outer"))
    return pd.concat(parts).sort_index()


def fetch_recent(past_days=5):
    """Last few days up to now, for the hourly pipeline."""
    base = dict(latitude=LAT, longitude=LON, timezone="GMT", past_days=past_days, forecast_days=1)
    wx = _frame(get_json("https://api.open-meteo.com/v1/forecast", {**base, "hourly": WX}), WX_MAP)
    aq = _frame(get_json("https://air-quality-api.open-meteo.com/v1/air-quality",
                         {**base, "hourly": AQ}), AQ_MAP)
    df = wx.join(aq, how="outer")
    return df[df.index <= pd.Timestamp.now(tz="UTC").floor("h")]
