"""Hourly ingestion: fetch -> fuse -> impute -> features -> store."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from agentweather import pipeline  # noqa: E402
from agentweather.store import get_store  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raw = pipeline.collect_recent()
    feats = pipeline.process(raw)
    n = pipeline.save(get_store(), raw, feats)
    print(f"ok: {len(feats)} rows processed, feature table now {n} rows, latest {feats.index.max()}")
