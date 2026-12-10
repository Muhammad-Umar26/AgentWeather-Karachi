"""Run the agent graph on the features the feature pipeline just produced.

    python scripts/feature_pipeline.py && python scripts/run_agents.py
"""
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
import pandas as pd  # noqa: E402
from agentweather.agents import graph  # noqa: E402
from agentweather.store import get_store  # noqa: E402
from agentweather.training.registry import HopsworksRegistry, LocalRegistry  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    path = ROOT / "data" / "latest_features.parquet"
    if not path.exists():
        sys.exit("data/latest_features.parquet is missing; run scripts/feature_pipeline.py first")
    feats = pd.read_parquet(path)
    features = feats.set_index(pd.to_datetime(feats.pop("timestamp"), utc=True)).sort_index()
    store = get_store()
    registry = (HopsworksRegistry(store.project) if os.getenv("STORE", "local").lower() == "hopsworks"
                else LocalRegistry())
    state = graph.run(store, registry, features)
    for table, (_, rows) in state["outputs"].items():
        print(f"{table}: {len(rows)} rows")
    for hazard in state.get("hazards", []):
        print(f"hazard: {hazard['hazard']} {hazard['level']} {hazard['value']} {hazard['unit']}")
    for error in state["errors"]:
        print("ERROR:", error)
    sys.exit(1 if state["errors"] else 0)
