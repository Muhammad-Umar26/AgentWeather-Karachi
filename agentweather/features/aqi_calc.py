"""US EPA AQI from pollutant concentrations (OpenWeather gives all values in ug/m3).

Simplifications (documented in the report): hourly values are used instead of
NowCast / 8h averages, and EPA's classic (pre-2024) PM2.5 breakpoints are used so the
scale matches AQICN.
"""
import math

# (conc_lo, conc_hi, aqi_lo, aqi_hi)
BP = {
    "pm2_5": [(0, 12.0, 0, 50), (12.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 150.4, 151, 200),
              (150.5, 250.4, 201, 300), (250.5, 350.4, 301, 400), (350.5, 500.4, 401, 500)],
    "pm10": [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150), (255, 354, 151, 200),
             (355, 424, 201, 300), (425, 504, 301, 400), (505, 604, 401, 500)],
    "o3": [(0, 54, 0, 50), (55, 70, 51, 100), (71, 85, 101, 150), (86, 105, 151, 200), (106, 200, 201, 300)],  # ppb
    "no2": [(0, 53, 0, 50), (54, 100, 51, 100), (101, 360, 101, 150), (361, 649, 151, 200),
            (650, 1249, 201, 300), (1250, 1649, 301, 400), (1650, 2049, 401, 500)],  # ppb
    "so2": [(0, 35, 0, 50), (36, 75, 51, 100), (76, 185, 101, 150), (186, 304, 151, 200),
            (305, 604, 201, 300), (605, 804, 301, 400), (805, 1004, 401, 500)],  # ppb
    "co": [(0, 4.4, 0, 50), (4.5, 9.4, 51, 100), (9.5, 12.4, 101, 150), (12.5, 15.4, 151, 200),
           (15.5, 30.4, 201, 300), (30.5, 40.4, 301, 400), (40.5, 50.4, 401, 500)],  # ppm
}
# ug/m3 -> EPA units at 25C, 1 atm
CONV = {"pm2_5": 1.0, "pm10": 1.0, "o3": 1 / 1.96, "no2": 1 / 1.88, "so2": 1 / 2.62, "co": 1 / 1145.0}


def _missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def sub_index(pollutant, conc):
    if _missing(conc):
        return None
    c = max(float(conc), 0.0)
    for lo, hi, ilo, ihi in BP[pollutant]:
        if c <= hi:
            return max(ilo, round((ihi - ilo) / (hi - lo) * (c - lo) + ilo))
    return BP[pollutant][-1][3]


def us_aqi(pm2_5=None, pm10=None, o3=None, no2=None, so2=None, co=None):
    """Overall AQI = max sub-index of available pollutants (ug/m3 in). NaN if nothing usable."""
    vals = {"pm2_5": pm2_5, "pm10": pm10, "o3": o3, "no2": no2, "so2": so2, "co": co}
    subs = []
    for p, v in vals.items():
        if _missing(v):
            continue
        s = sub_index(p, v * CONV[p])
        if s is not None:
            subs.append(s)
    return float(max(subs)) if subs else float("nan")


def category(aqi):
    for limit, name in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for Sensitive Groups"),
                        (200, "Unhealthy"), (300, "Very Unhealthy")]:
        if aqi <= limit:
            return name
    return "Hazardous"
