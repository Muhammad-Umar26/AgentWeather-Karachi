"""Drift Agent (rules only): data drift (PSI + KS), model drift (live MAE vs validation MAE),
and the actions taken when drift is found (GitHub Issue + retraining workflow)."""
import os
import numpy as np
import pandas as pd
import requests
from agentweather.config import RAIN_THRESHOLD_MM

DATA_FEATURES = ["temperature_c", "humidity_pct", "precip_mm", "uv_index", "wind_speed_kmh", "aqi"]
# One week of hourly weather is strongly autocorrelated, so the textbook PSI limit of 0.2 fires all the
# time (three or more features in half of all weeks, AQI alone in 98%). Each limit below is about the
# 95th percentile of the weekly PSI over 50 past weeks (never below 0.2).
PSI_LIMITS = {"temperature_c": 1.3, "humidity_pct": 2.0, "precip_mm": 0.2, "uv_index": 0.2,
              "wind_speed_kmh": 1.3, "aqi": 5.4}
DATA_FEATURES_FOR_ACTION = 2     # a single unusual feature is not a reason to retrain
MAE_RATIO_LIMIT = 1.5
MIN_HOURS = 24
# validation MAE is tiny for some targets (mostly-zero rain), so the comparison has a floor
MAE_FLOOR = {"temperature_c": 0.5, "humidity_pct": 3.0, "precip_mm": 0.1, "rain_prob": 0.1,
             "uv_index": 0.2, "wind_speed_kmh": 1.0, "wind_u": 1.0, "wind_v": 1.0, "aqi": 5.0}


def psi(reference, current, bins=5):
    """Population Stability Index over quantile bins of the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                  # (almost) constant reference: split into zero / above
        edges = np.array([-np.inf, edges[0], np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, edges)[0] / len(reference)
    actual = np.histogram(current, edges)[0] / len(current)
    expected, actual = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def data_drift(history, days=7, window_days=15):
    """Last `days` days against the same time of year in earlier data (comparing December with a
    whole year would always look like drift)."""
    from scipy.stats import ks_2samp

    start = history.index.max() - pd.Timedelta(days=days)
    current, past = history[history.index > start], history[history.index <= start]
    centre = (start + pd.Timedelta(days=days / 2)).dayofyear
    gap = np.abs(past.index.dayofyear - centre)
    reference = past[np.minimum(gap, 365 - gap) <= window_days]
    results = []
    for feature in DATA_FEATURES:
        ref, cur = reference[feature].dropna(), current[feature].dropna()
        if len(ref) < 100 or len(cur) < MIN_HOURS:
            continue
        score, limit = psi(ref.to_numpy(), cur.to_numpy()), PSI_LIMITS[feature]
        results.append({"metric": feature, "drift_type": "data", "score": score, "threshold": limit,
                        "drifted": score > limit,
                        "detail": f"PSI {score:.2f}, KS p={ks_2samp(ref, cur).pvalue:.1e}"})
    return results


def model_drift(ledger, actuals, metas, now, hours=72):
    """Mean absolute error of issued forecasts whose time has arrived, per target."""
    if ledger is None or ledger.empty:
        return []
    ledger = ledger.copy()
    ledger["target_time"] = pd.to_datetime(ledger["target_time"], utc=True)
    recent = ledger[(ledger["target_time"] > now - pd.Timedelta(hours=hours)) & (ledger["target_time"] <= now)]
    results = []
    for metric, group in recent.groupby("metric"):
        column = "precip_mm" if metric == "rain_prob" else metric
        mae_val = metas.get(metric, {}).get("metrics", {}).get("mae")
        if mae_val is None or column not in actuals:
            continue
        truth = actuals[column].reindex(group["target_time"]).to_numpy(dtype=float)
        if metric == "rain_prob":
            truth = np.where(np.isnan(truth), np.nan, truth >= RAIN_THRESHOLD_MM)
        error = np.abs(group["forecast"].to_numpy(dtype=float) - truth)
        error = error[~np.isnan(error)]
        if len(error) < MIN_HOURS:
            continue
        mae = float(error.mean())
        limit = MAE_RATIO_LIMIT * max(mae_val, MAE_FLOOR.get(metric, 0))
        results.append({"metric": metric, "drift_type": "model", "score": mae, "threshold": float(limit),
                        "drifted": mae > limit,
                        "detail": f"MAE {mae:.2f} over {len(error)} h; validation MAE {mae_val:.2f}"})
    return results


def needs_action(results):
    data = [r for r in results if r["drifted"] and r["drift_type"] == "data"]
    model = [r for r in results if r["drifted"] and r["drift_type"] == "model"]
    return bool(model) or len(data) >= DATA_FEATURES_FOR_ACTION


def act(results, post=requests.post, get=requests.get):
    """Alert the team (GitHub Issue, unless one is already open) and start retraining."""
    token, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not token or not repo:
        return "drift logged (not running on GitHub, so no issue or retraining)"
    api = f"https://api.github.com/repos/{repo}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    done = []
    try:
        open_issues = get(f"{api}/issues", params={"labels": "drift", "state": "open"},
                          headers=headers, timeout=30)
        if open_issues.status_code == 200 and open_issues.json():
            done.append("issue already open")
        else:
            lines = [f"- {r['drift_type']} drift in `{r['metric']}`: {r['detail']}"
                     for r in results if r["drifted"]]
            r = post(f"{api}/issues", headers=headers, timeout=30,
                     json={"title": "Drift detected", "labels": ["drift"], "body": "\n".join(lines)})
            done.append("issue opened" if r.status_code == 201 else f"issue failed (HTTP {r.status_code})")
        r = post(f"{api}/actions/workflows/train.yml/dispatches", headers=headers, timeout=30,
                 json={"ref": "main"})
        done.append("retraining started" if r.status_code == 204 else f"retraining failed (HTTP {r.status_code})")
    except requests.RequestException as e:
        done.append(f"GitHub request failed: {type(e).__name__}")
    return ", ".join(done)
