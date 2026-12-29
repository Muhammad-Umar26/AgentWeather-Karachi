"""Everything the website shows, gathered from the Feature Store into one JSON document.

The hourly job publishes it, so visitors never wait for the Feature Store and the website needs no keys.
Nothing secret may end up here: the file is public."""
import json
import logging
import re
from pathlib import Path
import numpy as np
import pandas as pd
from agentweather.agents import rules, writers
from agentweather.config import CITY, RAIN_THRESHOLD_MM, TIMEZONE
from agentweather.features.aqi_calc import category

log = logging.getLogger("snapshot")

OBSERVED = ["temperature_c", "humidity_pct", "precip_mm", "uv_index", "wind_speed_kmh", "wind_dir_deg", "aqi"]
EDA_METRICS = ["aqi", "temperature_c", "precip_mm", "humidity_pct", "uv_index", "wind_speed_kmh"]
HISTORY_H = 48
_SECRET = re.compile(r"(org_[A-Za-z0-9]+|gsk_[A-Za-z0-9]+|Bearer\s+\S+|(appid|token|key)=[^&\s\"']+)")


def redact(text):
    return _SECRET.sub("[redacted]", str(text))


def _table(store, name, **kwargs):
    """A table nothing has been logged to yet reads as empty."""
    try:
        df = store.read(name, **kwargs)
    except Exception as e:  # noqa: BLE001
        log.warning("could not read %s: %s", name, type(e).__name__)
        return pd.DataFrame()
    for column in ("timestamp", "target_time", "issued_at"):
        if column in df:
            df[column] = pd.to_datetime(df[column], utc=True)
    return df


def _records(df):
    """Rows as plain JSON values (NaN -> null, times -> ISO strings)."""
    return json.loads(df.to_json(orient="records", date_format="iso", date_unit="s", double_precision=4))


def _observations(store):
    df = _table(store, "weather_features", columns=["timestamp"] + OBSERVED)
    return df.set_index("timestamp").sort_index() if not df.empty else df


def _forecast(ledger, after):
    if ledger.empty:
        return pd.DataFrame()
    ahead = ledger[ledger["target_time"] > after]
    wide = ahead.pivot_table(index="target_time", columns="metric", values="forecast").sort_index().iloc[:24]
    return wide.drop(columns=["wind_u", "wind_v"], errors="ignore")


def _hazards(wide, alerts, now):
    if wide.empty:
        return []
    latest = {}
    if not alerts.empty:
        recent = alerts[alerts["timestamp"] > now - pd.Timedelta(hours=24)]  # older wording is out of date
        for r in recent.sort_values("timestamp").itertuples():
            latest[(r.hazard, r.audience)] = (r.message, r.generated_by)
    out = []
    for h in rules.evaluate(wide):
        fallback = writers.template_alerts([h])[h["hazard"]]
        messages = {a: latest.get((h["hazard"], a), (fallback[a], "template")) for a in writers.AUDIENCES}
        out.append({**h, "messages": {a: m for a, (m, _) in messages.items()},
                    "generated_by": messages["public"][1]})
    return out


def _report(reports):
    if reports.empty:
        return None
    latest = reports.sort_values("timestamp").iloc[-1]
    headline, _, body = latest["report_text"].strip().partition("\n")
    return {"headline": headline.strip("#* "), "body": body.strip(), "at": latest["timestamp"].isoformat(),
            "trigger": latest["trigger_type"], "by": latest["generated_by"]}


def _events(reports, alerts, drift, training):
    events = []
    for r in reports.itertuples():
        events.append((r.timestamp, "report", "Weather Report", f"Wrote the {r.trigger_type} report ({r.generated_by})"))
    if not alerts.empty:
        for (when, hazard, level), _ in alerts.groupby(["timestamp", "hazard", "severity"]):
            events.append((when, "alert", "Alert", f"Raised a {level} for {hazard.replace('_', ' ')}"))
    if not drift.empty:
        for when, group in drift.groupby("timestamp"):
            found = group[group["drifted"].astype(bool)]
            names = ", ".join(f"{r.metric} ({r.drift_type})" for r in found.itertuples()) or "nothing"
            actions = ", ".join(sorted(set(found["action_taken"]) - {"none"}))
            events.append((when, "drift", "Drift", f"Checked drift, flagged {names}"
                           + (f". Action: {actions}" if actions else "")))
    if not training.empty:
        for when, group in training.groupby("timestamp"):
            promoted = sorted(group.loc[group["promoted"].astype(bool), "target"])
            events.append((when, "training", "Training",
                           f"Retrained all models, promoted {', '.join(promoted) if promoted else 'none'}"))
    events.sort(key=lambda e: e[0], reverse=True)
    return [{"at": when.isoformat(), "kind": kind, "agent": agent, "text": text}
            for when, kind, agent, text in events[:40]]


def _live_error(ledger, observed, champions):
    if ledger.empty or observed.empty:
        return []
    validation = {c["target"]: c["mae"] for c in champions}
    past = ledger[ledger["target_time"] <= observed.index[-1]]
    out = []
    for metric, group in past.groupby("metric"):
        column = "precip_mm" if metric == "rain_prob" else metric
        if column not in observed or metric == "wind_dir_deg":
            continue
        truth = observed[column].reindex(group["target_time"]).to_numpy(dtype=float)
        if metric == "rain_prob":
            truth = np.where(np.isnan(truth), np.nan, truth >= RAIN_THRESHOLD_MM)
        error = np.abs(group["forecast"].to_numpy(dtype=float) - truth)
        error = error[~np.isnan(error)]
        if len(error):
            out.append({"metric": metric, "live_mae": round(float(error.mean()), 4), "hours": int(len(error)),
                        "validation_mae": validation.get(metric)})
    return out


def _llm(calls):
    if calls.empty:
        return {"calls": 0, "success_rate": None, "median_latency_ms": None, "failed": [], "recent": []}
    calls = calls.sort_values("timestamp", ascending=False).copy()
    for column in ("prompt", "response_text", "error"):
        calls[column] = calls[column].map(redact)
    ok = calls["status"] == "ok"
    columns = ["timestamp", "agent", "provider", "model", "status", "latency_ms"]
    return {"calls": int(len(calls)), "success_rate": float(ok.mean()),
            "median_latency_ms": float(calls.loc[ok, "latency_ms"].median()) if ok.any() else None,
            "failed": _records(calls.loc[~ok, columns + ["error"]].head(30)),
            "recent": _records(calls[columns + ["prompt", "response_text"]].head(5))}


def eda(observed):
    """Aggregates over the whole history, so the website can draw them itself."""
    if observed.empty:
        return None
    local = observed.tz_convert(TIMEZONE)
    summary = observed[EDA_METRICS].describe().T.reset_index(names="metric")
    summary = summary.rename(columns={"25%": "p25", "50%": "p50", "75%": "p75"})
    monthly = local[EDA_METRICS].groupby(local.index.month).mean()
    monthly["precip_mm"] = local["precip_mm"].resample("MS").sum().groupby(lambda t: t.month).mean()
    hourly = local[EDA_METRICS].groupby(local.index.hour).mean()
    histograms = {}
    for metric in EDA_METRICS:
        values = observed[metric].dropna()
        if metric == "precip_mm":
            values = values[values >= RAIN_THRESHOLD_MM]          # otherwise one bar of zeros
        if metric == "uv_index":
            values = values[values > 0]                           # night
        if len(values):
            counts, edges = np.histogram(values, bins=20, range=(values.min(), values.quantile(0.995)))
            histograms[metric] = [{"x": round(float((a + b) / 2), 2), "count": int(c)}
                                  for a, b, c in zip(edges[:-1], edges[1:], counts)]
    matrix = observed[EDA_METRICS].corr().round(2)
    categories = observed["aqi"].dropna().map(category).value_counts()
    return {"from": observed.index.min().isoformat(), "to": observed.index.max().isoformat(),
            "rows": int(len(observed)), "summary": _records(summary),
            "monthly": _records(monthly.reset_index(names="month")),
            "hourly": _records(hourly.reset_index(names="hour")), "histograms": histograms,
            "correlation": {"labels": EDA_METRICS, "matrix": json.loads(matrix.to_json(orient="values"))},
            "aqi_categories": [{"name": str(k), "share": round(float(v / categories.sum()), 4)}
                               for k, v in categories.items()]}


def _static_reports(folder):
    """Files committed with the Colab training run: first comparison table, wind direction, SHAP."""
    out = {"comparison": [], "wind_direction": None, "shap": {}}
    comparison = folder / "model_comparison.csv"
    if comparison.exists():
        out["comparison"] = _records(pd.read_csv(comparison)[["target", "model", "family", "rmse", "mae", "r2"]])
    direction = folder / "wind_direction.txt"
    if direction.exists():
        values = dict(line.split("=") for line in direction.read_text().split())
        out["wind_direction"] = {"model": float(values["model_mae_deg"]), "naive": float(values["naive_mae_deg"])}
    for path in sorted((folder / "figures").glob("shap_*.csv")):
        table = pd.read_csv(path, index_col=0).head(10)
        out["shap"][path.stem.removeprefix("shap_")] = [
            {"feature": str(name), "value": round(float(value), 5)} for name, value in table.iloc[:, 0].items()]
    return out


def build(store, champions=(), reports_dir="reports", now=None):
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    champions = list(champions)
    observed = _observations(store)
    ledger, reports, alerts = (_table(store, n) for n in ("forecast_ledger", "weather_reports", "alerts"))
    drift, calls, training = (_table(store, n) for n in ("drift_log", "agent_call_log", "training_runs"))

    observed_at = observed.index[-1] if not observed.empty else None
    wide = _forecast(ledger, observed_at) if observed_at is not None else pd.DataFrame()
    in_use = {}
    if not ledger.empty:
        latest = ledger.sort_values("issued_at").drop_duplicates("metric", keep="last")
        in_use = dict(zip(latest["metric"], latest["model_name"]))

    static = _static_reports(Path(reports_dir))
    automated = []
    if not training.empty:
        run = training[training["timestamp"] == training["timestamp"].max()]
        automated = _records(run[["target", "model", "family", "rmse", "mae", "r2"]])
    recent_drift = []
    if not drift.empty:
        shown = drift.sort_values("timestamp", ascending=False).head(60)
        shown = shown.assign(drifted=shown["drifted"].astype(bool))
        recent_drift = _records(shown[["timestamp", "drift_type", "metric", "score", "threshold", "drifted",
                                       "action_taken", "detail"]])

    return {
        "city": CITY, "generated_at": now.isoformat(),
        "observed_at": observed_at.isoformat() if observed_at is not None else None,
        "issued_at": ledger["issued_at"].max().isoformat() if not ledger.empty else None,
        "current": _records(observed.tail(1))[0] if not observed.empty else None,
        "history": _records(observed.tail(HISTORY_H).reset_index(names="t")) if not observed.empty else [],
        "forecast": _records(wide.reset_index(names="t")) if not wide.empty else [],
        "models_in_use": in_use,
        "hazards": _hazards(wide, alerts, now),
        "report": _report(reports),
        "events": _events(reports, alerts, drift, training),
        "models": {"champions": champions, "automated": automated, **static},
        "eda": eda(observed),
        "monitoring": {"drift": recent_drift, "drift_total": int(len(drift)),
                       "drift_events": int(drift["drifted"].astype(bool).sum()) if not drift.empty else 0,
                       "live_error": _live_error(ledger, observed, champions), "llm": _llm(calls)},
    }
