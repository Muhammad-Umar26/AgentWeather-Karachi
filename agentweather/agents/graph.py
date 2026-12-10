"""The LangGraph graph: load_state -> forecast -> alert -> drift -> [report?] -> save_state.

State is shared by all agents during a run; what must survive between runs (`memory`) is stored in
the `agent_state` table next to the Forecast Ledger."""
import json
import logging
import uuid
from typing import TypedDict
import pandas as pd
from langgraph.graph import END, START, StateGraph
from agentweather.agents import drift, rules, writers
from agentweather.agents.forecast import forecast, ledger_rows
from agentweather.agents.llm import LLM
from agentweather.config import TIMEZONE

log = logging.getLogger("agents")

REPORT_HOUR = 6              # local time of the daily report
MODEL_CHECK_EVERY_H = 6
RETRAIN_COOLDOWN_H = 12


class State(TypedDict, total=False):
    run_id: str
    now: pd.Timestamp
    memory: dict
    wide: pd.DataFrame
    metas: dict
    hazards: list
    new_hazards: list
    outputs: dict            # table name -> (key column, rows)
    errors: list


def _hours_since(stamp, now):
    return float("inf") if not stamp else (now - pd.Timestamp(stamp)).total_seconds() / 3600


def _rows(state, table, key, rows):
    outputs = dict(state.get("outputs", {}))
    outputs[table] = (key, outputs.get(table, (key, []))[1] + rows)
    return outputs


def build_graph(store, registry, llm, features, act=drift.act):
    def safe_read(name):
        try:
            return store.read(name)
        except Exception as e:  # noqa: BLE001  a table that does not exist yet is normal on day one
            log.warning("could not read %s: %s", name, type(e).__name__)
            return pd.DataFrame()

    def guarded(name, node):
        """A failing agent is recorded and the others still run."""
        def run(state):
            try:
                return node(state) or {}
            except Exception as e:  # noqa: BLE001
                log.exception("%s failed", name)
                return {"errors": state.get("errors", []) + [f"{name}: {type(e).__name__}: {str(e)[:200]}"]}
        return run

    def load_state(state):
        table = safe_read("agent_state")
        if table.empty:
            return {"memory": {}}
        latest = table.sort_values("timestamp").iloc[-1]
        return {"memory": json.loads(latest["state_json"])}

    def forecast_agent(state):
        wide, metas, errors = forecast(registry, features)
        frame = ledger_rows(wide, metas, state["run_id"], state["now"])
        return {"wide": wide, "metas": metas, "errors": state.get("errors", []) + errors,
                "outputs": _rows(state, "forecast_ledger", "forecast_id", frame.to_dict("records"))}

    def alert_agent(state):
        wide = state.get("wide")
        if wide is None or wide.empty or not len(wide.columns):
            return {"hazards": [], "new_hazards": []}
        hazards = rules.evaluate(wide)
        memory = dict(state["memory"])
        fresh, memory["active_alerts"] = rules.new_alerts(hazards, memory.get("active_alerts", {}), state["now"])
        out = {"hazards": hazards, "new_hazards": fresh, "memory": memory}
        if fresh:
            messages, generated_by = writers.write_alerts(llm, fresh)
            rows = [{"alert_id": uuid.uuid4().hex, "run_id": state["run_id"], "timestamp": state["now"],
                     "hazard": h["hazard"], "severity": h["level"], "value": h["value"], "unit": h["unit"],
                     "expected_at": h["when"], "rule_text": h["rule_text"], "audience": audience,
                     "message": text, "generated_by": generated_by}
                    for h in fresh for audience, text in messages[h["hazard"]].items()]
            out["outputs"] = _rows(state, "alerts", "alert_id", rows)
        return out

    def drift_agent(state):
        now, memory = state["now"], dict(state["memory"])
        results = []
        if _hours_since(memory.get("last_model_check"), now) >= MODEL_CHECK_EVERY_H:
            results += drift.model_drift(safe_read("forecast_ledger"), features, state.get("metas", {}), now)
            memory["last_model_check"] = now.isoformat()
        if _hours_since(memory.get("last_data_check"), now) >= 24:
            history = safe_read("weather_features")
            if not history.empty:
                history = history.set_index(pd.to_datetime(history.pop("timestamp"), utc=True)).sort_index()
                results += drift.data_drift(history)
                memory["last_data_check"] = now.isoformat()
        if not results:
            return {"memory": memory}
        action = "none"
        if drift.needs_action(results):
            if _hours_since(memory.get("last_retrain"), now) >= RETRAIN_COOLDOWN_H:
                action = act(results)
                memory["last_retrain"] = now.isoformat()
            else:
                action = "skipped: retraining cooldown"
        rows = [{"drift_id": uuid.uuid4().hex, "run_id": state["run_id"], "timestamp": now, **r,
                 "action_taken": action if r["drifted"] else "none"} for r in results]
        return {"memory": memory, "outputs": _rows(state, "drift_log", "drift_id", rows)}

    def report_trigger(state):
        local = state["now"].tz_convert(TIMEZONE)
        last = state["memory"].get("last_report_date")
        if state.get("new_hazards"):
            return "alert"
        if last is None or (local.date().isoformat() != last and local.hour >= REPORT_HOUR):
            return "daily"
        return None

    def weather_report_agent(state):
        trigger = report_trigger(state)
        text, generated_by = writers.write_report(llm, state["wide"], state.get("hazards", []))
        memory = dict(state["memory"])
        memory["last_report_date"] = state["now"].tz_convert(TIMEZONE).date().isoformat()
        row = {"report_id": uuid.uuid4().hex, "run_id": state["run_id"], "timestamp": state["now"],
               "trigger_type": trigger, "report_text": text, "generated_by": generated_by}
        return {"memory": memory, "outputs": _rows(state, "weather_reports", "report_id", [row])}

    def route(state):
        wide = state.get("wide")
        has_forecast = wide is not None and len(wide.columns) > 0
        return "weather_report_agent" if has_forecast and report_trigger(state) else "save_state"

    def save_state(state):
        errors = list(state.get("errors", []))
        outputs = dict(state.get("outputs", {}))
        if llm.calls:
            outputs["agent_call_log"] = ("call_id", llm.calls)
        outputs["agent_state"] = ("run_id", [{"run_id": state["run_id"], "timestamp": state["now"],
                                              "state_json": json.dumps(state.get("memory", {}))}])
        for table, (key, rows) in outputs.items():
            if not rows:
                continue
            try:
                store.upsert(table, pd.DataFrame(rows), key=key, wait=False)
            except Exception as e:  # noqa: BLE001
                log.exception("saving %s failed", table)
                errors.append(f"save {table}: {type(e).__name__}")
        return {"errors": errors, "outputs": outputs}

    graph = StateGraph(State)
    graph.add_node("load_state", guarded("load_state", load_state))
    graph.add_node("forecast_agent", guarded("forecast_agent", forecast_agent))
    graph.add_node("alert_agent", guarded("alert_agent", alert_agent))
    graph.add_node("drift_agent", guarded("drift_agent", drift_agent))
    graph.add_node("weather_report_agent", guarded("weather_report_agent", weather_report_agent))
    graph.add_node("save_state", save_state)
    graph.add_edge(START, "load_state")
    graph.add_edge("load_state", "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "drift_agent")
    graph.add_conditional_edges("drift_agent", route, ["weather_report_agent", "save_state"])
    graph.add_edge("weather_report_agent", "save_state")
    graph.add_edge("save_state", END)
    return graph.compile()


def run(store, registry, features, llm=None, now=None, act=drift.act):
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    run_id = f"{now:%Y%m%dT%H%M}-{uuid.uuid4().hex[:6]}"
    llm = llm or LLM(run_id)
    llm.run_id = run_id
    graph = build_graph(store, registry, llm, features, act=act)
    return graph.invoke({"run_id": run_id, "now": now, "memory": {}, "outputs": {}, "errors": []})
