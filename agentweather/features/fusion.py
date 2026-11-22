"""Fuse several sources into one record per UTC hour using a source-priority rule."""
import numpy as np
import pandas as pd
from agentweather.config import PRIORITY


def combine_raw(*frames):
    """Merge per-source frames (columns like 'openmeteo__temperature_c'), later frames fill gaps."""
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    out = frames[0]
    for f in frames[1:]:
        out = out.combine_first(f)
    out = out.sort_index()
    return out[~out.index.duplicated(keep="last")]


def fuse(raw, priority=PRIORITY):
    """Return one row per hour: <metric> plus source_<metric> telling which source supplied it."""
    idx = pd.date_range(raw.index.min(), raw.index.max(), freq="h", tz="UTC", name="timestamp")
    raw = raw.reindex(idx)
    out = pd.DataFrame(index=idx)
    for metric, sources in priority.items():
        vals = pd.Series(np.nan, index=idx, dtype=float)
        src = pd.Series(None, index=idx, dtype=object)
        for s in sources:
            col = f"{s}__{metric}"
            if col not in raw:
                continue
            take = vals.isna() & raw[col].notna()
            vals[take] = raw.loc[take, col].astype(float)
            src[take] = s
        out[metric] = vals
        out[f"source_{metric}"] = src
    return out
