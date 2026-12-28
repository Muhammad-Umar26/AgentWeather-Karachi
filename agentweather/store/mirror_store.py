"""Working copy of the Feature Store, used by the scheduled jobs.

Every Hopsworks write starts a job that is billed against the free budget, so the hourly pipeline
reads and writes local parquet files (kept on the repository's `store` branch) and
scripts/sync_feature_store.py copies the changed rows to Hopsworks once a day."""
import datetime as dt
import os
from functools import cached_property
from pathlib import Path
import pandas as pd
from agentweather.snapshot import redact
from agentweather.store.local_store import LocalStore

# the key column of every table
KEYS = {
    "raw_observations": "timestamp", "weather_features": "timestamp", "forecast_ledger": "forecast_id",
    "alerts": "alert_id", "weather_reports": "report_id", "drift_log": "drift_id",
    "agent_call_log": "call_id", "agent_state": "run_id", "training_runs": "record_id",
}


def clean(df):
    """One type per column whatever the source, so old and new rows can share a parquet file.
    Text is redacted because the files are public."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            out[col] = pd.to_datetime(s, utc=True)
        elif s.dtype.kind in "iub":
            out[col] = s.astype("int64")
        elif s.dtype.kind == "f":
            out[col] = s.astype("float64")
        elif s.dtype.kind == "M":
            out[col] = pd.to_datetime(s, utc=True)
        else:
            values = s.dropna()
            if values.empty:
                out[col] = pd.Series(float("nan"), index=s.index, dtype="float64")
            elif all(isinstance(v, dt.datetime) for v in values):
                out[col] = pd.to_datetime(s, utc=True)
            elif all(isinstance(v, str) for v in values):
                out[col] = s.fillna("").astype(str).map(redact)
            else:
                out[col] = pd.to_numeric(s, errors="coerce").astype("float64")
    return out


class MirrorStore(LocalStore):
    def __init__(self, root=None):
        super().__init__(root or os.getenv("STATE_DIR", "state"))
        self.pending = LocalStore(self.root / "pending")  # rows Hopsworks has not received yet

    def upsert(self, name, df, key="timestamp"):
        if key != KEYS[name]:
            raise ValueError(f"{name} is keyed on {KEYS[name]}, not {key}")
        rows = clean(df)
        super().upsert(name, rows, key)
        self.pending.upsert(name, rows, key)
        return len(rows)

    def read(self, name, columns=None, since=None):
        df = super().read(name, columns, since)
        if "timestamp" in df.columns:
            df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    def seed(self, name, df):
        """Store rows that are already in Hopsworks."""
        if not df.empty:
            clean(df).to_parquet(Path(self.root) / f"{name}.parquet", index=False)

    @cached_property
    def project(self):
        """Hopsworks login, only for the jobs that need the Model Registry."""
        from agentweather.store.hopsworks_store import HopsworksStore
        return HopsworksStore().project
