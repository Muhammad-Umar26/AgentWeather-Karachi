import os


def get_store():
    """STORE=local (default, parquet files in ./data) or STORE=hopsworks (added in phase 2)."""
    kind = os.getenv("STORE", "local").lower()
    if kind == "local":
        from agentweather.store.local_store import LocalStore
        return LocalStore()
    if kind == "hopsworks":
        from agentweather.store.hopsworks_store import HopsworksStore
        return HopsworksStore()
    raise ValueError(f"Unknown STORE={kind}")
