import pandas as pd
import pytest
from agentweather.sources.aqicn import parse

NOW = pd.Timestamp("2026-12-06 10:30", tz="UTC")


def reading(geo, iso):
    return {"city": {"name": "x", "geo": geo}, "time": {"iso": iso}, "aqi": 150}


def test_accepts_near_and_fresh():
    out = parse(reading([24.84, 67.01], "2026-12-06T15:00:00+05:00"), NOW)
    assert out["aqicn__aqi"].iloc[0] == 150


@pytest.mark.parametrize("geo,iso", [
    ([23.03, 72.46], "2026-12-06T15:00:00+05:00"),  # Ahmedabad: too far
    ([24.84, 67.01], "2025-03-04T16:00:00+05:00"),  # stale
])
def test_rejects_far_or_stale(geo, iso):
    with pytest.raises(RuntimeError):
        parse(reading(geo, iso), NOW)
