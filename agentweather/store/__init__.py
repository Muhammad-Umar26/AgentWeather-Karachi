import os


def get_store():
    """STORE=local (default, parquet files in ./data) STORE=hopsworks (Hopsworks Feature Store) or
    STORE=mirror (working copy that is synced to Hopsworks daily; used by the scheduled jobs)."""
    kind = os.getenv("STORE", "local").lower()
    if kind == "local":
        from agentweather.store.local_store import LocalStore
        return LocalStore()
    if kind == "mirror":
        from agentweather.store.mirror_store import MirrorStore
        return MirrorStore()
    if kind == "hopsworks":
        from agentweather.store.hopsworks_store import HopsworksStore
        return HopsworksStore()
    raise ValueError(f"Unknown STORE={kind}")
