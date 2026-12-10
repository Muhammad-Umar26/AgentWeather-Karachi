"""OpenWeather free endpoints: air pollution (current + history) and current weather."""
import os
import pandas as pd
from agentweather.config import LAT, LON
from agentweather.features.aqi_calc import us_aqi
from agentweather.sources.http import get_json

BASE = "https://api.openweathermap.org/data/2.5"


def _key():
    k = os.getenv("OPENWEATHER_API_KEY")
    if not k:
        raise RuntimeError("OPENWEATHER_API_KEY is not set")
    return k


def _pollution_frame(items):
    rows = []
    for it in items:
        c = it["components"]
        rows.append({"timestamp": pd.to_datetime(it["dt"], unit="s", utc=True),
                     "pm2_5": c.get("pm2_5"), "pm10": c.get("pm10"), "o3": c.get("o3"),
                     "no2": c.get("no2"), "so2": c.get("so2"), "co": c.get("co")})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index("timestamp").sort_index()
    df["aqi"] = [us_aqi(r.pm2_5, r.pm10, r.o3, r.no2, r.so2, r.co) for r in df.itertuples()]
    df.index = df.index.floor("h")
    df = df[~df.index.duplicated(keep="last")]
    df.columns = [f"openweather__{c}" for c in df.columns]
    return df


def to_unix(value):
    """Unix seconds from a date string or timestamp; naive values are taken as UTC."""
    t = pd.Timestamp(value)
    return int((t.tz_localize("UTC") if t.tzinfo is None else t).timestamp())


def fetch_pollution_history(start, end):
    """Hourly air pollution history (free). start/end: anything pandas can parse (UTC)."""
    s, e = to_unix(start), to_unix(end)
    parts, step = [], 90 * 86400
    for a in range(s, e, step):
        j = get_json(f"{BASE}/air_pollution/history",
                     {"lat": LAT, "lon": LON, "start": a, "end": min(a + step, e), "appid": _key()})
        parts.append(_pollution_frame(j.get("list", [])))
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts).sort_index() if parts else pd.DataFrame()


def fetch_current():
    """Current pollution + weather as a one-row frame at the current UTC hour."""
    key = _key()
    poll = _pollution_frame(get_json(f"{BASE}/air_pollution", {"lat": LAT, "lon": LON, "appid": key}).get("list", []))
    w = get_json(f"{BASE}/weather", {"lat": LAT, "lon": LON, "appid": key, "units": "metric"})
    ts = pd.Timestamp.now(tz="UTC").floor("h")
    row = pd.DataFrame({
        "openweather__temperature_c": [w["main"]["temp"]],
        "openweather__humidity_pct": [w["main"]["humidity"]],
        "openweather__wind_speed_kmh": [w["wind"].get("speed", 0) * 3.6],
        "openweather__wind_dir_deg": [w["wind"].get("deg")],
        "openweather__precip_mm": [(w.get("rain") or {}).get("1h", 0.0)],
    }, index=pd.DatetimeIndex([ts], name="timestamp"))
    if not poll.empty:
        poll.index = pd.DatetimeIndex([ts], name="timestamp")
        row = row.join(poll)
    return row
