import pandas as pd
from agentweather.sources.openweather import to_unix


def test_to_unix_accepts_naive_and_aware():
    expected = 1735689600  # 2025-01-01 00:00 UTC
    assert to_unix("2025-01-01") == expected
    assert to_unix(pd.Timestamp("2025-01-01", tz="UTC")) == expected
    assert to_unix(pd.Timestamp("2025-01-01 05:00", tz="Asia/Karachi")) == expected
