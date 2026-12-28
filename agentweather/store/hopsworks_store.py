"""Hopsworks Feature Store backend. Same interface as LocalStore (read / upsert)."""
import logging
import os
import time
import pandas as pd

DEFAULT_HOST = "eu-west.cloud.hopsworks.ai"
ATTEMPTS = 3
STUCK_MINUTES = 30  # write jobs normally finish in about 2 minutes
WRITE_JOBS = ("offline_fg_materialization", "compute_stats")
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


def stop_stuck_jobs(jobs, now=None):
    """Stop write jobs that never finished. A hung one keeps its share of the free tier's CPU quota, so
    later jobs are rejected, and Hopsworks silently skips new writes to its table. Returns job names."""
    now = now or pd.Timestamp.now(tz="UTC")
    stopped = []
    for job in jobs:
        if not job.name.endswith(WRITE_JOBS):
            continue
        for run in job.get_executions() or []:
            age = now - pd.to_datetime(run.submission_time, utc=True)
            if run.final_status == "UNDEFINED" and age > pd.Timedelta(minutes=STUCK_MINUTES):
                log.warning("stopping stuck job %s, started %s", job.name, run.submission_time)
                run.stop()
                stopped.append(job.name)
    return stopped


class HopsworksStore:
    def __init__(self):
        import hopsworks

        self.project = hopsworks.login(
            host=os.getenv("HOPSWORKS_HOST") or DEFAULT_HOST,
            api_key_value=os.environ["HOPSWORKS_API_KEY"],
            project=os.environ["HOPSWORKS_PROJECT"],
        )
        self.fs = self.project.get_feature_store()
        self._jobs_checked = False

    def _check_jobs(self):
        """Once per process, before the first write."""
        if self._jobs_checked:
            return
        self._jobs_checked = True
        try:
            stop_stuck_jobs(self.project.get_job_api().get_jobs())
        except Exception as e:  # noqa: BLE001 - housekeeping must not block the write
            log.warning("could not check for stuck jobs: %s", type(e).__name__)

    def upsert(self, name, df, key="timestamp"):
        """Insert rows; rows with an existing key are replaced. Returns the number of rows sent.
        Hopsworks adds event_time (the `timestamp` column) to the record key, so a row that will be
        updated must keep the same timestamp.

        Waits for the Hopsworks write job. Jobs must run one after another: the free tier allows 6 CPUs
        per project and rejects jobs started together."""
        self._check_jobs()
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
            statistics_config=False,  # every insert would start a second, billed job
        )
        if fg.id is not None and fg.statistics_config.enabled:  # tables created before that setting
            fg.statistics_config = False
            fg.update_statistics_config()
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

    def read(self, name, columns=None, since=None):
        """columns: subset to fetch. since: only newer rows (tables keyed on `ts` only)."""
        fg = self.fs.get_feature_group(name, version=1)
        if fg is None:
            return pd.DataFrame()
        query = fg.select(columns) if columns else fg.select_all()
        if since is not None:
            query = query.filter(fg.get_feature("ts") >= int(since.timestamp()))
        # the query service occasionally refuses a read that works a moment later
        for attempt in range(1, ATTEMPTS + 1):
            try:
                df = query.read().drop(columns="ts", errors="ignore")
                break
            except Exception as e:  # noqa: BLE001
                if attempt == ATTEMPTS:
                    raise
                log.warning("read of %s failed (attempt %d): %s", name, attempt, type(e).__name__)
                time.sleep(10 * attempt)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.sort_values("timestamp").reset_index(drop=True)
        return df
