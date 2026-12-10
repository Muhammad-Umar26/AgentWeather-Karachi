"""Fixed hazard rules (PLAN.md 2.8). Rules decide WHETHER there is a hazard; the LLM only words it.
Severity: 1 advisory, 2 warning, 3 severe."""
import numpy as np
import pandas as pd
from agentweather.config import TIMEZONE

LEVELS = {1: "advisory", 2: "warning", 3: "severe"}


def heat_index_c(temp_c, humidity):
    """NOAA Rothfusz regression; below 27 C the air temperature is returned."""
    t = np.asarray(temp_c, dtype=float) * 9 / 5 + 32
    r = np.asarray(humidity, dtype=float)
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r - 6.83783e-3 * t * t
          - 5.481717e-2 * r * r + 1.22874e-3 * t * t * r + 8.5282e-4 * t * r * r - 1.99e-6 * t * t * r * r)
    return np.where(np.asarray(temp_c, dtype=float) >= 27, (hi - 32) * 5 / 9, temp_c)


def _levels(values, thresholds, below=False):
    """Severity per hour for ascending severity thresholds."""
    out = pd.Series(0, index=values.index)
    for level, limit in enumerate(thresholds, start=1):
        if limit is not None:
            out[(values <= limit) if below else (values >= limit)] = level
    return out


def _hazard(name, levels, values, unit, rule, lowest=False):
    if levels.max() <= 0:
        return None
    severity = int(levels.max())
    at_peak = values[levels == severity]
    peak_time = at_peak.idxmin() if lowest else at_peak.idxmax()
    value = float(at_peak[peak_time])
    first = peak_time.tz_convert(TIMEZONE)      # the time of the quoted value
    return {"hazard": name, "severity": severity, "level": LEVELS[severity], "value": round(value, 1),
            "unit": unit, "when": first.strftime("%a %H:%M"), "rule_text": rule}


def evaluate(forecast):
    """forecast: next 24 h, indexed by target time (UTC), one column per metric. Missing columns
    are skipped. Returns a list of hazards, most severe first."""
    f = forecast
    found = []
    if "aqi" in f:
        found.append(_hazard("air_quality", _levels(f["aqi"], [101, 151, 201]), f["aqi"], "US AQI",
                             "AQI >=101 advisory, >=151 warning, >=201 severe (>=301 hazardous)"))
    if "temperature_c" in f:
        t = f["temperature_c"]
        found.append(_hazard("heat", _levels(t, [38, 42, 45]), t, "C", "temperature >=38/42/45 C"))
        found.append(_hazard("cold", _levels(t, [5, 2, 0], below=True), t, "C",
                             "temperature <=5/2/0 C", lowest=True))
    if "rain_prob" in f or "precip_mm" in f:
        levels = pd.Series(0, index=f.index)
        value, unit = None, ""
        if "rain_prob" in f:
            levels[f["rain_prob"] >= 0.7] = 1
            value, unit = f["rain_prob"] * 100, "% chance of rain"
        if "precip_mm" in f:
            total = float(f["precip_mm"].sum())
            wet = (f["precip_mm"] >= 7.6) | ((total >= 30) & (f["precip_mm"] > 0))
            levels[wet] = 2
            if total >= 50:
                levels[f["precip_mm"] > 0] = 3
            if levels.max() >= 2 or value is None:
                value, unit = f["precip_mm"], "mm/h"
        found.append(_hazard("rain", levels, value, unit,
                             "rain probability >=70% advisory; >=7.6 mm/h or >=30 mm/24h warning; "
                             ">=50 mm/24h severe"))
    if "humidity_pct" in f and "temperature_c" in f:
        h, t = f["humidity_pct"], f["temperature_c"]
        muggy = ((h >= 85) & (t >= 30)) | (h <= 20)
        found.append(_hazard("humidity", muggy.astype(int), h, "% humidity",
                             "humidity >=85% with >=30 C, or <=20%", lowest=bool((h <= 20).any())))
        index = pd.Series(heat_index_c(t, h), index=f.index)
        found.append(_hazard("heat_index", _levels(index, [None, 41, 54]), index, "C heat index",
                             "heat index >=41 C warning, >=54 C severe"))
    if "uv_index" in f:
        found.append(_hazard("uv", _levels(f["uv_index"], [6, 8, 11]), f["uv_index"], "UV index",
                             "UV >=6/8/11"))
    if "wind_speed_kmh" in f:
        found.append(_hazard("wind", _levels(f["wind_speed_kmh"], [39, 50, 62]), f["wind_speed_kmh"],
                             "km/h", "wind >=39/50/62 km/h"))
    return sorted((h for h in found if h), key=lambda h: -h["severity"])


def new_alerts(hazards, active, now, repeat_after_h=12):
    """Which hazards deserve a new message? Those not alerted before, or now more severe. A hazard
    that vanished and came back within `repeat_after_h` hours is not repeated.
    Returns (new hazards, updated memory)."""
    memory = {name: info for name, info in active.items()
              if now - pd.Timestamp(info["last_seen"]) < pd.Timedelta(hours=repeat_after_h)}
    fresh = []
    for h in hazards:
        old = memory.get(h["hazard"])
        if old is None or h["severity"] > old["severity"]:
            fresh.append(h)
        memory[h["hazard"]] = {"severity": h["severity"], "last_seen": now.isoformat()}
    return fresh, memory
