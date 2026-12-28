"""Parquet-backed store used for local development and tests. Same interface as the Hopsworks store."""
from pathlib import Path
import pandas as pd


class LocalStore:
    def __init__(self, root="data"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name):
        return self.root / f"{name}.parquet"

    def read(self, name, columns=None, since=None):
        p = self._path(name)
        if not p.exists():
            return pd.DataFrame()
        df = pd.read_parquet(p, columns=columns)
        return df if since is None else df[pd.to_datetime(df["timestamp"], utc=True) >= since]

    def upsert(self, name, df, key="timestamp"):
        """Insert rows, replacing existing rows with the same key. df must have `key` as a column."""
        old = self.read(name)
        both = pd.concat([old, df], ignore_index=True) if not old.empty else df.copy()
        both = both.drop_duplicates(subset=key, keep="last").sort_values(key).reset_index(drop=True)
        both.to_parquet(self._path(name), index=False)
        return len(both)
