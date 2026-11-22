import pandas as pd
from agentweather.store.local_store import LocalStore


def test_upsert_replaces_same_key(tmp_path):
    s = LocalStore(tmp_path)
    t = pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC")
    s.upsert("x", pd.DataFrame({"timestamp": t, "v": [1, 2, 3]}))
    n = s.upsert("x", pd.DataFrame({"timestamp": t[1:], "v": [20, 30]}))
    out = s.read("x")
    assert n == 3 and out["v"].tolist() == [1, 20, 30]
