"""Model registry: one champion per target. LocalRegistry (models/) or Hopsworks Model Registry."""
import json
import shutil
import tempfile
from pathlib import Path
import joblib

PREFIX = "aw_"


def _write(folder, model, meta):
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.joblib", compress=3)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))


def _read(folder):
    folder = Path(folder)
    return joblib.load(folder / "model.joblib"), json.loads((folder / "meta.json").read_text())


class LocalRegistry:
    def __init__(self, root="models"):
        self.root = Path(root)

    def load(self, target):
        """(model, meta) of the current champion, or (None, None)."""
        folder = self.root / target
        return _read(folder) if (folder / "model.joblib").exists() else (None, None)

    def save(self, target, model, meta):
        _write(self.root / target, model, meta)


class HopsworksRegistry:
    """Only promoted models are registered, so the highest version is the champion."""

    def __init__(self, project=None):
        if project is None:
            from agentweather.store.hopsworks_store import HopsworksStore
            project = HopsworksStore().project
        self.mr = project.get_model_registry()

    def load(self, target):
        models = self.mr.get_models(PREFIX + target) or []
        if not models:
            return None, None
        latest = max(models, key=lambda m: m.version)
        model, meta = _read(latest.download())
        return model, {**meta, "version": latest.version}

    def save(self, target, model, meta):
        folder = Path(tempfile.mkdtemp())
        try:
            _write(folder, model, meta)
            entry = self.mr.python.create_model(
                name=PREFIX + target,
                metrics={k: float(meta["metrics"][k]) for k in ("rmse", "mae", "r2")},
                description=f"{meta['model']} ({meta['family']}), trained {meta['trained_at']}",
            )
            entry.save(str(folder))
        finally:
            shutil.rmtree(folder, ignore_errors=True)


def get_registry(kind):
    return HopsworksRegistry() if kind == "hopsworks" else LocalRegistry()
