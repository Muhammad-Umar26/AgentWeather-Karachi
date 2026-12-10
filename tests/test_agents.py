"""Agent tests with the naive baseline as a stand-in model and a fake LLM endpoint: no training,
no model inference and no network."""
import json
import pandas as pd
import pytest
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
