"""Forecast Agent: champion model per target -> the next 24 hours. No LLM."""
import logging
import pandas as pd
from agentweather.config import HORIZON_H
from agentweather.features.impute import wind_direction
from agentweather.training.data import TARGETS

log = logging.getLogger("forecast_agent")


def forecast(registry, feats, targets=tuple(TARGETS)):
    """feats: recent hourly feature rows (UTC index). The newest 24 rows each predict 24 h ahead.
    Returns (wide frame indexed by target time, {target: meta}, errors)."""
    target_times = feats.index[-HORIZON_H:] + pd.Timedelta(hours=HORIZON_H)
    wide = pd.DataFrame(index=target_times)
    metas, errors = {}, []
    for target in targets:
        try:
            model, meta = registry.load(target)
            if model is None:
                raise LookupError("no model in the registry")
            values = pd.Series(model.predict(feats), index=feats.index).iloc[-HORIZON_H:]
            if values.isna().any():
                raise ValueError("model returned missing values")
            wide[target] = values.to_numpy(dtype=float)
            metas[target] = meta
        except Exception as e:  # noqa: BLE001  one broken model must not stop the other forecasts
            log.exception("forecast failed for %s", target)
            errors.append(f"forecast {target}: {type(e).__name__}: {str(e)[:200]}")
    if {"wind_u", "wind_v"} <= set(wide):
        wide["wind_dir_deg"] = wind_direction(wide["wind_u"], wide["wind_v"])
    return wide, metas, errors


def ledger_rows(wide, metas, run_id, now):
    """One row per metric and target hour; a re-issued forecast replaces the old row. Hopsworks adds the
    event time (`timestamp`) to the record key, so it must be the target time, not the run time."""
    rows = []
    for metric in wide.columns:
        meta = metas.get(metric, {})
        for target_time, value in wide[metric].items():
            rows.append({
                "forecast_id": f"{metric}|{target_time:%Y-%m-%dT%H}", "run_id": run_id, "timestamp": target_time,
                "issued_at": now,
                "forecast_time": target_time - pd.Timedelta(hours=HORIZON_H), "target_time": target_time,
                "metric": metric, "forecast": float(value),
                "model_name": meta.get("model", "derived"), "model_version": str(meta.get("version", ""))})
    return pd.DataFrame(rows)
