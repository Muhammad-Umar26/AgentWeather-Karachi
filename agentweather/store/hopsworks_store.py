"""Hopsworks Feature Store backend. Same interface as LocalStore (read / upsert)."""
import logging
import os
import time
import pandas as pd

DEFAULT_HOST = "eu-west.cloud.hopsworks.ai"
ATTEMPTS = 3
log = logging.getLogger("hopsworks_store")


def add_integer_key(df):
    """Hopsworks/Hudi crashes when updating rows keyed on a timestamp column (Instant cannot be cast
    to Long), so timestamp-keyed tables use `ts` (Unix seconds) as primary key instead."""
    out = df.copy()
    out["ts"] = (pd.to_datetime(out["timestamp"], utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
    return out


def prepare(df):
    """Give columns stable types, because a feature group's schema is fixed on first insert."""
    out = df.copy()
    for col in out.columns:
        kind = out[col].dtype.kind
        if kind in "iub":
            out[col] = out[col].astype("int64")
        elif kind == "f":
            out[col] = out[col].astype("float64")
        elif kind == "O":
            out[col] = out[col].fillna("").astype(str)
    return out


class HopsworksStore:
    def __init__(self):
        import hopsworks

        self.project = hopsworks.login(
            host=os.getenv("HOPSWORKS_HOST") or DEFAULT_HOST,
            api_key_value=os.environ["HOPSWORKS_API_KEY"],
            project=os.environ["HOPSWORKS_PROJECT"],
        )
        self.fs = self.project.get_feature_store()

    def upsert(self, name, df, key="timestamp"):
        """Insert rows; rows with an existing key are replaced. Returns the number of rows sent.
        Hopsworks adds event_time (the `timestamp` column) to the record key, so a row that will be
        updated must keep the same timestamp.

        Waits for the Hopsworks write job. Jobs must run one after another: the free tier allows 6 CPUs
        per project and rejects jobs started together."""
        rows = len(df)
        if key == "timestamp":
            df, key = add_integer_key(df), "ts"
        fg = self.fs.get_or_create_feature_group(
            name=name,
            version=1,
            primary_key=[key],
            hudi_precombine_key=key,
            event_time="timestamp" if "timestamp" in df.columns else None,
            online_enabled=False,
            time_travel_format="HUDI",  # Delta direct writes fail from outside Hopsworks
            description=f"AgentWeather {name}",
        )
        data = prepare(df)
        # Hopsworks sometimes fails to start its job; re-inserting is safe (upsert on primary key).
        for attempt in range(1, ATTEMPTS + 1):
            try:
                fg.insert(data, write_options={"wait_for_job": True})
                break
            except Exception as e:  # noqa: BLE001
                if attempt == ATTEMPTS:
                    raise
                log.warning("insert into %s failed (attempt %d): %s", name, attempt, type(e).__name__)
                time.sleep(60 * attempt)
        return rows

    def read(self, name):
        fg = self.fs.get_feature_group(name, version=1)
        if fg is None:
            return pd.DataFrame()
        df = fg.read().drop(columns="ts", errors="ignore")
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.sort_values("timestamp").reset_index(drop=True)
        return df
