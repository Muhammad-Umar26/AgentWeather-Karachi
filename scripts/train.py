"""Train, compare and promote models. Run on Google Colab or CI, not on a low-power PC.

    python scripts/train.py --data api --mode full          # Colab, first training
    python scripts/train.py --data hopsworks --registry hopsworks --mode ci
    python scripts/train.py --data api --mode smoke --targets aqi   # quick wiring test
"""
import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
import pandas as pd  # noqa: E402
from agentweather.training import data, evaluate, models  # noqa: E402
from agentweather.training.registry import get_registry  # noqa: E402

log = logging.getLogger("train")


def predict_validation(model, history, val):
    """Predict with full history available (sequence models need it), keep the validation rows."""
    return pd.Series(model.predict(history), index=history.index).loc[val.index].to_numpy()


def train_target(target, history, train, val, registry, mode):
    rows, fitted, preds = [], {}, {}
    y = val[data.TARGETS[target][0]].to_numpy()
    for model in models.candidates(target, mode):
        try:
            model.fit(train)
            preds[model.name] = predict_validation(model, history, val)
            result = evaluate.scores(y, preds[model.name])
        except Exception:  # noqa: BLE001  one failing family must not lose the others
            log.exception("%s / %s failed", target, model.name)
            continue
        if data.TARGETS[target][2] == "classification" and len(set(y)) == 2:
            from sklearn.metrics import roc_auc_score
            result["auc"] = float(roc_auc_score(y, preds[model.name]))
        fitted[model.name] = model
        rows.append({"target": target, "model": model.name, "family": model.family, **result})
        log.info("%-15s %-14s rmse=%.4f mae=%.4f r2=%.3f", target, model.name,
                 result["rmse"], result["mae"], result["r2"])
    best = min(rows, key=lambda r: r["rmse"])

    champion, meta = registry.load(target)
    champion_rmse = None
    if champion is not None:                      # re-score on the SAME validation window
        champion_rmse = evaluate.scores(y, predict_validation(champion, history, val))["rmse"]
    promote = evaluate.should_promote(best["rmse"], champion_rmse)
    reason = ("no champion yet" if champion is None else
              f"candidate rmse {best['rmse']:.4f} vs champion {meta['model']} {champion_rmse:.4f}")
    if promote:
        registry.save(target, fitted[best["model"]], {
            "target": target, "model": best["model"], "family": best["family"],
            "metrics": {k: best[k] for k in ("rmse", "mae", "r2")},
            "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "val_start": val.index.min().isoformat(), "val_end": val.index.max().isoformat()})
    log.info("%s: %s %s (%s)", target, "PROMOTED" if promote else "kept champion", best["model"], reason)
    for row in rows:
        row.update(selected=row["model"] == best["model"], promoted=promote and row["model"] == best["model"],
                   reason=reason)
    return rows, fitted, preds


def log_training_run(table):
    """Keep every comparison and promotion decision in the Feature Store (for the dashboard).
    With STORE=mirror the rows are queued and reach Hopsworks with the daily sync."""
    try:
        from agentweather.store import get_store
        now = pd.Timestamp.now(tz="UTC")
        rows = table.reindex(columns=["target", "model", "family", "rmse", "mae", "r2", "selected",
                                      "promoted", "reason"]).copy()
        rows["timestamp"] = now
        rows["record_id"] = [f"{now:%Y%m%dT%H%M}|{t}|{m}" for t, m in zip(rows["target"], rows["model"])]
        get_store().upsert("training_runs", rows, key="record_id")
    except Exception:  # noqa: BLE001  logging must never fail a training run
        log.exception("could not log the training run")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["local", "hopsworks", "api"], default="local")
    ap.add_argument("--registry", choices=["local", "hopsworks"], default="local")
    ap.add_argument("--mode", choices=["full", "ci", "smoke"], default="full")
    ap.add_argument("--targets", nargs="*", default=list(data.TARGETS))
    ap.add_argument("--no-shap", action="store_true")
    args = ap.parse_args()

    history = data.load_features(args.data)
    if args.mode == "smoke":
        history = history.iloc[-24 * 90:]
    train, val = data.time_split(history)
    log.info("train %s -> %s (%d rows) | val %s -> %s (%d rows)", train.index.min(), train.index.max(),
             len(train), val.index.min(), val.index.max(), len(val))
    registry = get_registry(args.registry)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)

    results, best_preds = [], {}
    for target in args.targets:
        rows, fitted, preds = train_target(target, history, train, val, registry, args.mode)
        results += rows
        winner = next(r["model"] for r in rows if r["selected"])
        best_preds[target] = preds[winner]
        if not args.no_shap and args.mode != "smoke":
            from agentweather.training.explain import explain
            for name in {"random_forest", winner}:
                if not isinstance(fitted.get(name), models.SklearnModel):
                    continue
                try:
                    explain(fitted[name], val, reports / "figures", f"{target}_{name}")
                except Exception:  # noqa: BLE001
                    log.exception("SHAP failed for %s / %s", target, name)

    table = pd.DataFrame(results)
    table.to_csv(reports / "model_comparison.csv", index=False)
    if args.registry == "hopsworks":
        log_training_run(table)
    if {"wind_u", "wind_v"} <= set(best_preds):
        error = evaluate.direction_error_deg(val["target_wind_u"], val["target_wind_v"],
                                             best_preds["wind_u"], best_preds["wind_v"])
        naive = evaluate.direction_error_deg(val["target_wind_u"], val["target_wind_v"],
                                             val["wind_u"], val["wind_v"])
        (reports / "wind_direction.txt").write_text(f"model_mae_deg={error:.1f}\nnaive_mae_deg={naive:.1f}\n")
        log.info("wind direction MAE: model %.1f deg, naive %.1f deg", error, naive)
    print(table[["target", "model", "rmse", "mae", "r2", "selected", "promoted"]].to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
