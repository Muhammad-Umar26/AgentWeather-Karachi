import numpy as np
import pandas as pd
from agentweather.features.aqi_calc import us_aqi, sub_index, category
from agentweather.features.engineering import build_features, feature_columns
from agentweather.features.fusion import fuse
from agentweather.features.impute import add_wind_components, impute, wind_direction
from agentweather.pipeline import process


def make_raw(n=24 * 10, seed=0):
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC", name="timestamp")
    rng = np.random.default_rng(seed)
    h = np.arange(n)
    return pd.DataFrame({
        "openmeteo__temperature_c": 25 + 5 * np.sin(h / 24 * 2 * np.pi) + rng.normal(0, .2, n),
        "openmeteo__humidity_pct": 60 + rng.normal(0, 3, n),
        "openmeteo__precip_mm": np.where(rng.random(n) > .9, rng.random(n), 0),
        "openmeteo__uv_index": np.clip(8 * np.sin(h / 24 * 2 * np.pi), 0, None),
        "openmeteo__wind_speed_kmh": 12 + rng.normal(0, 2, n),
        "openmeteo__wind_dir_deg": (200 + rng.normal(0, 10, n)) % 360,
        "openweather__aqi": 100 + rng.normal(0, 10, n),
        "openmeteo__aqi": 90 + rng.normal(0, 10, n),
    }, index=idx)


def test_aqi_breakpoints():
    assert sub_index("pm2_5", 0) == 0
    assert sub_index("pm2_5", 12.0) == 50
    assert sub_index("pm2_5", 35.4) == 100
    assert sub_index("pm2_5", 150.4) == 200
    assert sub_index("pm10", 154) == 100
    assert sub_index("pm2_5", 9999) == 500


def test_aqi_takes_max_and_converts_units():
    assert us_aqi(pm2_5=35.4, pm10=10) == 100
    # 100 ug/m3 NO2 ~ 53 ppb -> AQI ~50
    assert 48 <= us_aqi(no2=100) <= 52
    assert np.isnan(us_aqi())
    assert category(160) == "Unhealthy"


def test_fusion_uses_priority_and_falls_back():
    raw = make_raw(48)
    raw.loc[raw.index[5], "openweather__aqi"] = np.nan
    f = fuse(raw)
    assert f["source_aqi"].iloc[0] == "openweather"
    assert f["source_aqi"].iloc[5] == "openmeteo"  # fell back
    assert f["aqi"].iloc[5] == raw["openmeteo__aqi"].iloc[5]


def test_imputation_flags_and_gap_rules():
    raw = make_raw(24 * 5)
    f = add_wind_components(fuse(raw))
    f.loc[f.index[50:52], "temperature_c"] = np.nan      # short gap -> interpolate
    f.loc[f.index[80:90], "humidity_pct"] = np.nan       # long gap -> yesterday / hour mean
    out = impute(f)
    assert out["temperature_c"].notna().all() and out["humidity_pct"].notna().all()
    assert out["imputed_temperature_c"].sum() == 2
    assert out["imputed_humidity_pct"].sum() == 10
    lo, hi = f["temperature_c"].iloc[49], f["temperature_c"].iloc[52]
    assert min(lo, hi) <= out["temperature_c"].iloc[50] <= max(lo, hi)


def test_wind_direction_roundtrip():
    d = pd.Series([0.0, 90.0, 180.0, 270.0, 359.0, 45.0])
    s = pd.Series([10.0] * 6)
    u = -s * np.sin(np.deg2rad(d))
    v = -s * np.cos(np.deg2rad(d))
    assert np.allclose(wind_direction(u, v), d % 360, atol=1e-6)


def test_targets_are_24h_shift_and_no_leakage():
    raw = make_raw()
    feats = process(raw)
    assert feats["target_aqi"].iloc[-24:].isna().all()          # newest 24h: forecast-only
    assert feats["target_aqi"].iloc[:-24].notna().all()
    t = feats.index[10]
    assert feats.loc[t, "target_temperature_c"] == feats.loc[t + pd.Timedelta(hours=24), "temperature_c"]
    # changing the future must not change features at t
    raw2 = raw.copy()
    raw2.iloc[-30:, raw2.columns.get_loc("openmeteo__temperature_c")] += 50
    feats2 = process(raw2)
    cols = feature_columns(feats)
    pd.testing.assert_frame_equal(feats.loc[:t, cols], feats2.loc[:t, cols])


def test_rain_target_is_binary():
    feats = process(make_raw())
    vals = feats["target_rain"].dropna().unique()
    assert set(vals) <= {0.0, 1.0}


def test_nowcast_and_averaging():
    from agentweather.features.aqi_calc import aqi_series, nowcast
    idx = pd.date_range("2025-01-01", periods=24, freq="h", tz="UTC")
    steady = pd.Series(35.4, index=idx)
    assert np.isclose(nowcast(steady).iloc[-1], 35.4)
    spike = pd.Series(20.0, index=idx)
    spike.iloc[-1] = 500.0
    assert 20 < nowcast(spike).iloc[-1] < 500  # a single spike is damped
    df = pd.DataFrame({p: np.nan for p in ["pm10", "o3", "no2", "so2", "co"]}, index=idx)
    df.insert(0, "pm2_5", steady)
    assert aqi_series(df).iloc[-1] == 100
