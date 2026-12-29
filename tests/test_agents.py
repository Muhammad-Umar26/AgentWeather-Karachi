"""Agent tests with the naive baseline as a stand-in model and a fake LLM endpoint: no training,
no model inference and no network."""
import json
import pandas as pd
import pytest
from agentweather import snapshot
from agentweather.agents import drift, graph, rules, writers
from agentweather.agents.llm import LLM
from agentweather.pipeline import process
from agentweather.store.local_store import LocalStore
from agentweather.training import models
from tests.test_features import make_raw


class NaiveRegistry:
    def load(self, target):
        return models.Naive(target), {"model": "naive", "metrics": {"mae": 1.0}}


class Reply:
    def __init__(self, status, content=""):
        self.status_code, self.headers, self.text = status, {}, "error body"
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def frame(**columns):
    index = pd.date_range("2026-06-01", periods=24, freq="h", tz="UTC")
    return pd.DataFrame(columns, index=index)


def test_rules_levels_and_heat_index():
    hazards = {h["hazard"]: h for h in rules.evaluate(frame(
        aqi=160.0, temperature_c=43.0, humidity_pct=45.0, uv_index=2.0, wind_speed_kmh=55.0,
        precip_mm=0.0, rain_prob=0.1))}
    assert hazards["air_quality"]["level"] == "warning"
    assert hazards["heat"]["level"] == "warning"
    assert hazards["wind"]["level"] == "warning"
    assert hazards["heat_index"]["severity"] == 3
    assert "uv" not in hazards and "rain" not in hazards
    heavy = rules.evaluate(frame(precip_mm=3.0, rain_prob=0.9))
    assert heavy[0]["hazard"] == "rain" and heavy[0]["level"] == "severe"


def test_alerts_are_not_repeated_but_escalation_is():
    now = pd.Timestamp("2026-06-01", tz="UTC")
    fresh, memory = rules.new_alerts([{"hazard": "heat", "severity": 1}], {}, now)
    assert fresh
    fresh, memory = rules.new_alerts([{"hazard": "heat", "severity": 1}], memory, now + pd.Timedelta(hours=1))
    assert not fresh
    fresh, memory = rules.new_alerts([{"hazard": "heat", "severity": 2}], memory, now + pd.Timedelta(hours=2))
    assert fresh


def test_llm_falls_back_to_second_model_then_template():
    replies = iter([Reply(401), Reply(200, "hello")])
    llm = LLM("r", api_key="k", post=lambda *a, **k: next(replies), sleep=lambda s: None)
    assert llm.complete("a", "s", "u", "tmpl") == ("hello", llm.models[1])
    assert [c["status"] for c in llm.calls] == ["error", "ok"]

    broken = LLM("r", api_key="k", post=lambda *a, **k: Reply(500), sleep=lambda s: None)
    assert broken.complete("a", "s", "u", "tmpl") == ("tmpl", "template")
    assert [c["status"] for c in broken.calls] == ["error"] * 6 + ["fallback"]


def test_incomplete_alert_answer_is_rejected():
    parse = writers.parse_alerts([{"hazard": "heat"}])
    with pytest.raises(ValueError):
        parse(json.dumps({"heat": {"public": "x"}}))


def test_data_and_model_drift():
    index = pd.date_range("2025-01-01", periods=24 * 400, freq="h", tz="UTC")
    history = pd.DataFrame({f: pd.Series(range(len(index)), index=index) % 24 for f in drift.DATA_FEATURES})
    assert not any(r["drifted"] for r in drift.data_drift(history))
    history.iloc[-24 * 7:] += 100
    shifted = drift.data_drift(history)
    assert all(r["drifted"] for r in shifted) and drift.needs_action(shifted)

    now = index[-1]
    ledger = pd.DataFrame({"metric": "aqi", "target_time": index[-48:], "forecast": 200.0})
    actuals = pd.DataFrame({"aqi": 100.0}, index=index)
    result = drift.model_drift(ledger, actuals, {"aqi": {"metrics": {"mae": 10.0}}}, now)
    assert result[0]["drifted"] and result[0]["score"] == 100.0


def test_graph_runs_saves_logs_and_remembers(tmp_path):
    store = LocalStore(tmp_path)
    features = process(make_raw(24 * 8))
    features["temperature_c"] = 43.0                      # force a heat warning
    llm = LLM("r", api_key="k", post=lambda *a, **k: Reply(500), sleep=lambda s: None)
    now = features.index[-1] + pd.Timedelta(minutes=15)
    first = graph.run(store, NaiveRegistry(), features, llm=llm, now=now, act=lambda results: "test")
    assert not first["errors"], first["errors"]
    assert len(store.read("forecast_ledger")) == 24 * 10          # 9 targets + wind direction
    assert set(store.read("alerts")["audience"]) == {"public", "sensitive", "outdoor"}
    assert store.read("weather_reports").iloc[0]["trigger_type"] == "alert"
    assert (store.read("agent_call_log")["status"] == "fallback").sum() == 2

    before = store.read("forecast_ledger").set_index("forecast_id")["timestamp"]
    second = graph.run(store, NaiveRegistry(), features, llm=LLM("r", api_key=""),
                       now=now + pd.Timedelta(hours=1), act=lambda results: "test")
    assert not second["errors"]
    assert "alerts" not in second["outputs"] and "weather_reports" not in second["outputs"]
    assert len(store.read("forecast_ledger")) == 24 * 10          # re-issued rows replace old ones
    after = store.read("forecast_ledger").set_index("forecast_id")["timestamp"]
    assert after.sort_index().equals(before.sort_index())     # event time is part of Hopsworks' key


def test_alert_time_is_the_time_of_the_quoted_value():
    temps = [39.0] * 24
    temps[9] = 41.0
    hazard = rules.evaluate(frame(temperature_c=temps))[0]
    assert hazard["value"] == 41.0 and hazard["when"].endswith("14:00")     # 09:00 UTC in Karachi


def test_website_snapshot_is_complete_valid_json_and_has_no_secrets(tmp_path):
    store = LocalStore(tmp_path)
    features = process(make_raw(24 * 8))
    features["temperature_c"] = 43.0
    now = features.index[-1] + pd.Timedelta(minutes=15)
    store.upsert("weather_features", features.reset_index())
    leaky = LLM("r", api_key="k", post=lambda *a, **k: Reply(500), sleep=lambda s: None)
    graph.run(store, NaiveRegistry(), features, llm=leaky, now=now, act=lambda results: "test")
    calls = store.read("agent_call_log")
    calls.loc[0, "error"] = "rate limit for org_abc123 appid=SECRET123"
    store.upsert("agent_call_log", calls, key="call_id")

    data = snapshot.build(store, reports_dir=tmp_path, now=now)
    text = json.dumps(data, allow_nan=False)
    assert len(data["forecast"]) == 24 and data["current"] and data["report"]["headline"]
    assert data["hazards"][0]["messages"].keys() == writers.AUDIENCES.keys()
    assert data["monitoring"]["llm"]["failed"] and data["eda"]["rows"] == len(features)
    assert "org_abc123" not in text and "SECRET123" not in text


def test_only_old_unfinished_write_jobs_are_stopped():
    from types import SimpleNamespace as NS

    from agentweather.store.hopsworks_store import stop_stuck_jobs

    stopped = []

    def job(name, status, submitted):
        run = NS(final_status=status, submission_time=submitted, stop=lambda: stopped.append(name))
        return NS(name=name, get_executions=lambda: [run])

    jobs = [
        job("a_1_offline_fg_materialization", "UNDEFINED", "2026-12-16T23:03:42.000Z"),
        job("b_1_offline_fg_materialization", "UNDEFINED", "2026-12-28T11:55:00.000Z"),
        job("c_1_compute_stats", "FAILED", "2026-12-16T23:03:42.000Z"),
        job("someone_elses_job", "UNDEFINED", "2026-12-16T23:03:42.000Z"),
    ]
    stop_stuck_jobs(jobs, now=pd.Timestamp("2026-12-28T12:00:00Z"))
    assert stopped == ["a_1_offline_fg_materialization"]


def test_mirror_keeps_one_type_per_column_and_queues_for_sync(tmp_path):
    from agentweather.store.mirror_store import MirrorStore
    from scripts.sync_feature_store import sync

    store = MirrorStore(tmp_path)
    now = pd.Timestamp("2026-12-29T00:00:00Z")
    store.seed("drift_log", pd.DataFrame([{"drift_id": "a", "timestamp": now, "drifted": 1, "note": None}]))
    store.upsert("drift_log", pd.DataFrame([{"drift_id": "b", "timestamp": now, "drifted": False,
                                             "note": "failed: Bearer abc123"}]), key="drift_id")
    table = store.read("drift_log")
    assert list(table["drifted"]) == [1, 0]
    assert "abc123" not in " ".join(table["note"].fillna(""))

    sent = []

    class Fake:
        def upsert(self, name, df, key):
            sent.append((name, list(df[key])))

    assert sync(store, Fake()) == ["drift_log"]
    assert sent == [("drift_log", ["b"])]  # seeded rows are already in Hopsworks
    assert sync(store, Fake()) == []


def test_state_branch_round_trip(tmp_path, monkeypatch):
    import subprocess

    from agentweather.store.mirror_store import MirrorStore
    from scripts import state_branch

    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    monkeypatch.setenv("STATE_REMOTE", str(remote))
    rows = pd.DataFrame({"timestamp": [pd.Timestamp("2026-12-29T00:00:00Z")], "aqi": [90.0]})

    class Hopsworks:
        def read(self, name):
            return rows if name == "weather_features" else pd.DataFrame()

    first = MirrorStore(tmp_path / "one")
    state_branch.pull(first, source=Hopsworks())      # no branch yet: restored from Hopsworks
    first.upsert("weather_features", rows.assign(aqi=95.0))
    state_branch.push(first)

    second = MirrorStore(tmp_path / "two")
    state_branch.pull(second, source=None)
    assert list(second.read("weather_features")["aqi"]) == [95.0]
    assert list(second.pending.read("weather_features")["aqi"]) == [95.0]


def test_hourly_job_looks_back_far_enough_to_close_a_gap(tmp_path):
    from agentweather.pipeline import days_to_fetch

    store = LocalStore(tmp_path)
    now = pd.Timestamp("2026-12-29T12:00:00Z")
    assert days_to_fetch(store, now) == 5
    store.upsert("weather_features", pd.DataFrame({"timestamp": [now - pd.Timedelta(days=9)]}))
    assert days_to_fetch(store, now) == 11


def test_a_lone_openweather_reading_does_not_set_the_aqi():
    from agentweather.pipeline import smooth_openweather_aqi

    hours = pd.date_range("2026-12-28T20:00:00Z", periods=4, freq="h", name="timestamp")
    pollutants = {"pm2_5": 14.0, "pm10": 30.0, "o3": 90.0, "no2": 10.0, "so2": 5.0, "co": 300.0}
    raw = pd.DataFrame({f"openweather__{k}": [None, None, None, v] for k, v in pollutants.items()}, index=hours)
    assert pd.isna(smooth_openweather_aqi(raw)["openweather__aqi"].iloc[-1])


def test_air_quality_wording_is_given_the_epa_category():
    from agentweather.agents import writers

    hazard = {"hazard": "air_quality", "level": "advisory", "value": 126.6, "unit": "US AQI", "when": "Tue 21:00"}
    assert "Unhealthy for Sensitive Groups" in writers.describe(hazard)
    assert "Unhealthy for Sensitive Groups" in writers.template_alerts([hazard])["air_quality"]["public"]
