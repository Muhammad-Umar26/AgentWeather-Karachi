"""AQICN (WAQI) real-time station AQI. No history, so it is a live fallback / cross-check only."""
import os
import pandas as pd
from agentweather.config import LAT, LON
from agentweather.sources.http import get_json


def fetch_current():
    token = os.getenv("AQICN_TOKEN")
    if not token:
        raise RuntimeError("AQICN_TOKEN is not set")
    j = get_json(f"https://api.waqi.info/feed/geo:{LAT};{LON}/", {"token": token})
    if j.get("status") != "ok":
        raise RuntimeError(f"AQICN returned status {j.get('status')}")
    ts = pd.Timestamp.now(tz="UTC").floor("h")
    aqi = pd.to_numeric(j["data"].get("aqi"), errors="coerce")
    return pd.DataFrame({"aqicn__aqi": [aqi]}, index=pd.DatetimeIndex([ts], name="timestamp"))
