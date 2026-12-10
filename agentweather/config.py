"""Central configuration for AgentWeather (city: Karachi)."""
CITY = "Karachi"
LAT, LON = 24.8607, 67.0011
TIMEZONE = "Asia/Karachi"
HORIZON_H = 24

# Base hourly metrics kept in the fused table.
BASE_METRICS = [
    "temperature_c", "humidity_pct", "precip_mm", "uv_index",
    "wind_speed_kmh", "wind_u", "wind_v", "aqi",
]

# Source priority per metric (first non-null wins). Primary sources are the ones
# that also have history, so training and live data come from the same place.
PRIORITY = {
    "temperature_c": ["openmeteo", "openweather"],
    "humidity_pct": ["openmeteo", "openweather"],
    "precip_mm": ["openmeteo", "openweather"],
    "uv_index": ["openmeteo"],
    "wind_speed_kmh": ["openmeteo", "openweather"],
    "wind_dir_deg": ["openmeteo", "openweather"],
    "aqi": ["openweather", "aqicn", "openmeteo"],
}

RAIN_THRESHOLD_MM = 0.1
MAX_INTERP_GAP_H = 3

# Groq models, tried in order before the fixed template fallback.
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
