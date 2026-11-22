"""Historical backfill with the SAME processing as the hourly job.

    python scripts/backfill.py --start 2024-01-01 --end 2025-11-20
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
import pandas as pd  # noqa: E402
from agentweather import pipeline  # noqa: E402
from agentweather.store import get_store  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=(pd.Timestamp.now() - pd.Timedelta(days=730)).strftime("%Y-%m-%d"))
    ap.add_argument("--end", default=(pd.Timestamp.now() - pd.Timedelta(days=2)).strftime("%Y-%m-%d"))
    a = ap.parse_args()
    raw = pipeline.collect_history(a.start, a.end)
    feats = pipeline.process(raw)
    n = pipeline.save(get_store(), raw, feats)
    with_target = int(feats["target_aqi"].notna().sum())
    print(f"ok: {len(feats)} rows ({with_target} with targets), table now {n} rows, {feats.index.min()} -> {feats.index.max()}")
