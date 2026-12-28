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
    store = get_store()
    raw = pipeline.collect_recent(pipeline.days_to_fetch(store))
    feats = pipeline.process(raw)
    # handed to the agents in the same job: the Feature Store takes minutes to make new rows readable
    Path("data").mkdir(exist_ok=True)
    feats.reset_index().to_parquet("data/latest_features.parquet", index=False)
    n = pipeline.save(store, raw, feats)
    print(f"ok: {len(feats)} rows processed, feature rows written: {n}, latest {feats.index.max()}")
