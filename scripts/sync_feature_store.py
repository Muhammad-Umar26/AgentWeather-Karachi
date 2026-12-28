"""Copy the rows that changed since the last sync to the Hopsworks Feature Store: one job per table.

Run once a day. Rows stay pending until Hopsworks accepts them, so a failed day loses nothing."""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from agentweather.store.mirror_store import KEYS, MirrorStore  # noqa: E402

log = logging.getLogger("sync")


def sync(mirror, hopsworks):
    """Returns the tables sent. Stops at the first failure: if one job is rejected, the rest will be too."""
    sent = []
    for name, key in KEYS.items():
        rows = mirror.pending.read(name)
        if rows.empty:
            continue
        hopsworks.upsert(name, rows, key=key)
        (mirror.pending.root / f"{name}.parquet").unlink()
        log.info("sent %s: %d rows", name, len(rows))
        sent.append(name)
    return sent


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from agentweather.store.hopsworks_store import HopsworksStore

    print(f"synced {len(sync(MirrorStore(), HopsworksStore()))} tables")
