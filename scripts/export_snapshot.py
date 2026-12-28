"""Write the website's data file from the store.

    python scripts/export_snapshot.py                         # -> web/public/dashboard.json (local preview)
    python scripts/export_snapshot.py --out snapshot/dashboard.json
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from agentweather import snapshot  # noqa: E402
from agentweather.store import get_store  # noqa: E402
from agentweather.training.data import TARGETS  # noqa: E402

log = logging.getLogger("export")


def champions(project):
    """Current model per target with its validation scores (metadata only, nothing is downloaded)."""
    rows = []
    try:
        registry = project.get_model_registry()
        for target in TARGETS:
            models = registry.get_models("aw_" + target) or []
            if models:
                latest = max(models, key=lambda m: m.version)
                name, _, family = latest.description.split(",")[0].partition(" ")
                rows.append({"target": target, "model": name, "family": family.strip("()"),
                             "version": latest.version, **latest.training_metrics})
    except Exception as e:  # noqa: BLE001  the rest of the page is still useful
        log.warning("model registry unavailable: %s", type(e).__name__)
    return rows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "web" / "public" / "dashboard.json"))
    args = ap.parse_args()
    store = get_store()
    models = champions(store.project) if os.getenv("STORE", "local").lower() != "local" else []
    data = snapshot.build(store, champions=models, reports_dir=ROOT / "reports")
    if not data["forecast"]:
        sys.exit("no forecast available; keeping the previously published file")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB), observed at {data['observed_at']}")
