import pandas as pd
from agentweather.store.hopsworks_store import add_integer_key


def test_integer_key_is_unix_seconds():
    t = pd.date_range("2025-01-01", periods=2, freq="h", tz="UTC")
    assert add_integer_key(pd.DataFrame({"timestamp": t}))["ts"].tolist() == [1735689600, 1735693200]
