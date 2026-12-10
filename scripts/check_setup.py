"""Check that every API key in .env works. Never prints key values.

    python scripts/check_setup.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import requests  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from agentweather.config import GROQ_MODELS  # noqa: E402
from agentweather.sources import aqicn  # noqa: E402
LAT, LON = 24.8607, 67.0011


def _status(name, ok, msg):
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {msg}")
    return ok


def check_openweather():
    k = os.getenv("OPENWEATHER_API_KEY")
    if not k:
        return _status("OpenWeather", False, "OPENWEATHER_API_KEY is empty in .env")
    r = requests.get("https://api.openweathermap.org/data/2.5/air_pollution",
                     params={"lat": LAT, "lon": LON, "appid": k}, timeout=20)
    if r.status_code == 200:
        return _status("OpenWeather", True, "air pollution endpoint works")
    if r.status_code == 401:
        return _status("OpenWeather", False, "401 - key wrong, or not activated yet (can take up to ~2 hours after signup)")
    return _status("OpenWeather", False, f"HTTP {r.status_code}")


def check_aqicn():
    if not os.getenv("AQICN_TOKEN"):
        return _status("AQICN", False, "AQICN_TOKEN is empty in .env")
    try:
        aqi = aqicn.fetch_current()["aqicn__aqi"].iloc[0]
    except RuntimeError as e:
        if "stale" in str(e) or "km away" in str(e):
            return _status("AQICN", True, f"token works, but no usable data: {e} (pipeline will skip it)")
        return _status("AQICN", False, str(e))
    return _status("AQICN", True, f"AQI now {aqi}")


def check_groq():
    k = os.getenv("GROQ_API_KEY")
    if not k:
        return _status("Groq", False, "GROQ_API_KEY is empty in .env")
    r = requests.get("https://api.groq.com/openai/v1/models",
                     headers={"Authorization": f"Bearer {k}"}, timeout=20)
    if r.status_code == 200:
        ids = [m["id"] for m in r.json().get("data", [])]
        has = [m for m in GROQ_MODELS if m in ids]
        return _status("Groq", bool(has), f"key works; planned models available: {has}")
    return _status("Groq", False, f"HTTP {r.status_code}")


def check_hopsworks():
    k, p = os.getenv("HOPSWORKS_API_KEY"), os.getenv("HOPSWORKS_PROJECT")
    if not k or not p:
        return _status("Hopsworks", False, "HOPSWORKS_API_KEY / HOPSWORKS_PROJECT is empty in .env")
    try:
        import hopsworks
    except ImportError:
        return _status("Hopsworks", False, "package missing: pip install hopsworks")
    try:
        host = os.getenv("HOPSWORKS_HOST") or "eu-west.cloud.hopsworks.ai"
        project = hopsworks.login(host=host, api_key_value=k, project=p)
        project.get_feature_store()
        return _status("Hopsworks", True, f"logged in, project '{project.name}', feature store reachable")
    except Exception as e:  # noqa: BLE001
        return _status("Hopsworks", False, f"{type(e).__name__}: {str(e)[:150]}")


if __name__ == "__main__":
    results = []
    for check in (check_openweather, check_aqicn, check_groq, check_hopsworks):
        try:
            results.append(check())
        except Exception as e:  # noqa: BLE001
            results.append(_status(check.__name__, False, type(e).__name__))
    sys.exit(0 if all(results) else 1)
