"""AQICN (WAQI) real-time station AQI. No history, so it is a live fallback / cross-check only.

AQICN can answer with a station that is far away or has stopped reporting, so a reading is
accepted only if the station is near the city AND the reading is recent.
"""
import math
import os
import pandas as pd
from agentweather.config import CITY, LAT, LON
from agentweather.sources.http import get_json

MAX_KM = 100
MAX_AGE_H = 6


def _distance_km(lat, lon):
    dx = (lon - LON) * math.cos(math.radians(LAT))
    return 111.2 * math.hypot(lat - LAT, dx)


def parse(data, now):
    """Return a one-row frame, or raise if the station is too far or the reading too old."""
    name = data["city"]["name"]
    km = _distance_km(*data["city"]["geo"])
    if km > MAX_KM:
        raise RuntimeError(f"station '{name}' is {km:.0f} km away")
    seen = pd.Timestamp(data["time"]["iso"]).tz_convert("UTC")
    if now - seen > pd.Timedelta(hours=MAX_AGE_H):
        raise RuntimeError(f"station '{name}' is stale (last reading {seen:%Y-%m-%d})")
    aqi = pd.to_numeric(data.get("aqi"), errors="coerce")
    return pd.DataFrame({"aqicn__aqi": [aqi]},
                        index=pd.DatetimeIndex([now.floor("h")], name="timestamp"))


def fetch_current():
    token = os.getenv("AQICN_TOKEN")
    if not token:
        raise RuntimeError("AQICN_TOKEN is not set")
    j = get_json(f"https://api.waqi.info/feed/{CITY.lower()}/", {"token": token})
    if j.get("status") != "ok":
        raise RuntimeError(f"AQICN returned status {j.get('status')}")
    return parse(j["data"], pd.Timestamp.now(tz="UTC"))
