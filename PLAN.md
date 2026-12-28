# AgentWeather — Implementation Plan

Constraint: **free services only.** Every service below has a free tier that needs no credit card.

---

## 1. Services and accounts (all free)

| Purpose | Service | Free-tier notes |
|---|---|---|
| Live weather + air pollution | **OpenWeather** (Current Weather, Air Pollution current/forecast/**history**) | 60 calls/min, 1M/month. Air Pollution *history* back to Nov 2020 is free. We do **not** use One Call 3.0 because it asks for a card. |
| Live station AQI | **AQICN** (WAQI feed API) | Free token, real-time only (no hourly history). |
| Historical weather + UV + gap filling | **Open-Meteo** (Forecast, Historical Forecast, Air Quality APIs) | No key, free for non-commercial use. This is the only free source with hourly history for UV, humidity, wind and precipitation. |
| Feature Store + Model Registry + logs | **Hopsworks** Serverless (app.hopsworks.ai) | Free tier. We'll check the account works on day 1 because the whole design depends on it. |
| LLM | **Groq** (`llama-3.3-70b-versatile`, then `llama-3.1-8b-instant`) | Free API key with rate limits. Optional second provider: **Google Gemini** free tier. |
| Scheduling / CI/CD | **GitHub Actions** | Unlimited minutes **only on a public repo**. An hourly job on a private repo would go over the 2,000 min/month limit, so the repo must be public. |
| Dashboard host | **Streamlit Community Cloud** | Free, deploys from a public GitHub repo. |

**You'll need to create:** a GitHub account with a public repo, plus Hopsworks, OpenWeather, AQICN and Groq accounts (and optionally Gemini) and a Streamlit Cloud login. Keys go in `.env` locally, in GitHub Secrets for CI, and in Streamlit Secrets for the dashboard. Keys are never committed.

---

## 2. Key design decisions

### 2.1 Which source feeds which metric (fusion by source priority)
The biggest risk in this project is **train/serve skew**. The backfill can only come from sources that have history, so the live pipeline has to use the *same* primary source for each metric. If it didn't, the models would be trained on one source and fed another.

| Metric | Primary (history + live) | Fallback 1 | Fallback 2 |
|---|---|---|---|
| AQI (US EPA, 0–500) | OpenWeather Air Pollution → we calculate US AQI from PM2.5, PM10, O₃, NO₂, SO₂ and CO using the EPA breakpoint formula | AQICN station AQI (live only) | Open-Meteo CAMS `us_aqi` |
| Temperature, Humidity | Open-Meteo | OpenWeather current | — |
| Precipitation (mm) | Open-Meteo | OpenWeather (`rain.1h`) | — |
| UV Index | Open-Meteo | — | — |
| Wind speed + direction | Open-Meteo | OpenWeather current | — |

- **Raw observations from every source** are stored as they arrive in a `raw_observations` feature group. This keeps "keep both" available for analysis and the report.
- **Fused record:** one row per hour (UTC, floored to the hour) with a `source_<metric>` column showing which source won.
- AQICN can't be a model feature because it has no history. It acts as a live fallback and a cross-check, and we report how far it differs from the primary source.

### 2.2 Imputation strategy (documented in the report)
1. **Short gaps (≤ 3 h):** time-based linear interpolation. Wind direction is interpolated as u/v vector components, never as degrees.
2. **Longer gaps:** fill from the next source in the priority list.
3. **Still missing:** fill from the same hour the previous day, then from the hour-of-day mean over the last 14 days.
4. Every imputed value gets an `imputed_<metric>` flag (0/1). The flags are used as features and counted on the dashboard.

### 2.3 What "24-hour-ahead forecast" means here
Each target is `y(t+24)`, built by shifting observations back 24 hours as the brief describes. Every hourly run takes the **newest 24 rows** of features, which have no target yet, and predicts from them. That gives one forecast for **each of the next 24 hours** (t+1 … t+24), which is the 24-hour curve the dashboard shows.

### 2.4 Targets (one model per target)
| Target | Type | Notes |
|---|---|---|
| `aqi` | regression | |
| `temperature_c` | regression | |
| `humidity_pct` | regression | clipped to 0–100 |
| `uv_index` | regression | clipped to ≥ 0 (it's 0 at night) |
| `precip_mm` | regression | clipped to ≥ 0 |
| `rain_prob` | **classification** (rain = precip ≥ 0.1 mm) | the model outputs a probability (0–100 %). Evaluated with RMSE/MAE on the probability (Brier-style) plus AUC. |
| `wind_speed_kmh` | regression | |
| `wind_u`, `wind_v` | regression | used to rebuild **wind direction** from the components, which avoids the 359°→0° jump |

### 2.5 Features
- **Time features:** hour, day of week, month, day of year, plus sin/cos encodings of each.
- **Lag features:** each metric at t, t−1, t−3, t−6, t−24.
- **Rate of change:** Δ over 1 h, 3 h and 24 h.
- **Rolling features:** mean and std over 3 h, 6 h and 24 h; rolling 24 h precipitation sum.
- The imputation flags.

### 2.6 Models (at least three families, each compared to a naive baseline)
For **every target**:
1. **Naive baseline:** the value from 24 h ago (`y(t)` as the prediction for `y(t+24)`).
2. **Statistical:** SARIMAX with Fourier terms for the daily cycle as exogenous inputs. This is much faster than a seasonal `s=24` model, and we train it on the most recent ~90 days to keep run time down.
3. **Classical ML:** Ridge and Random Forest (scikit-learn), with Logistic Regression and an RF classifier for rain probability.
4. **Deep learning:** a small LSTM in PyTorch (CPU only) that reads a 48-hour input window.

- **Split:** time-based. The last 15 % of history is validation and the earlier 85 % is training. There's no shuffling. Hyperparameter tuning uses TimeSeriesSplit inside the training part.
- **Metrics:** RMSE, MAE and R² for each target, model and baseline, saved as a comparison table.
- **Selection:** the best model per target, by validation RMSE, becomes the candidate.
- **Promotion rule:** the candidate replaces the current production model in the Hopsworks Model Registry **only if its validation RMSE beats the current champion's on the same validation window**. The current champion is re-scored on the new window so the comparison is fair. Every decision is logged.
- **Explainability:** SHAP (TreeExplainer on the Random Forest; KernelExplainer on a sample for other winners). SHAP is computed at training time and saved with the model as summary plots and mean |SHAP| values. LIME explains one live forecast per day for the dashboard's "why this forecast?" view.

### 2.7 Agentic layer: one LangGraph graph
```
START → load_state → forecast_agent → alert_agent → drift_agent
      → [new alert OR daily report due?] ── yes → weather_report_agent → save_state → END
                                          └─ no ─────────────────────→ save_state → END
```
- **Shared state** (a `TypedDict`) holds run_id, latest features, forecasts, alerts, drift results, the report, and the time of the last report and last retrain. It's loaded from Hopsworks at the start of each run and saved at the end, as a state snapshot next to the **Forecast Ledger**, so agents keep context between hourly runs. This is what lets the graph spot a *new* alert and enforce a retrain cooldown.
- **Forecast Agent:** loads the champion model per target from the registry, predicts the next 24 h for every target, writes them to the Forecast Ledger and passes them on in state. It uses no LLM.
- **Alert Agent:** **fixed rules** decide *whether* there is a hazard (thresholds below). The LLM only **writes** the message for each audience: the general public, sensitive groups and outdoor workers. If the LLM fails, a fixed template writes the message instead.
- **Weather Report Agent:** the LLM writes one news-style report (headline, summary, a short paragraph per metric, then advisories) from the forecasts and alerts. It runs once a day (06:00 local) and whenever a new alert appears.
- **Drift Agent** (rule-based, no LLM needed):
  - **Data drift:** compares each key feature over the last 7 days with the training window, using PSI (Population Stability Index) and a KS test. Drift is flagged when **PSI > 0.2**.
  - **Model drift:** matches past ledger forecasts to the actual values once they arrive. If the rolling 72 h MAE is more than **1.5×** the validation MAE, that counts as drift.
  - **Action when drift crosses a threshold:** log the event, alert the team by opening a GitHub Issue through the API and showing it on the dashboard, and **trigger the training workflow** with `workflow_dispatch`. A 12 h cooldown stops repeated retrains.
- **LLM fallback chain** (every attempt is logged): Groq 70B → Groq 8B → Gemini (if a key is set) → a fixed template. Each call gets a timeout and 2 retries with backoff.

### 2.8 Alert rules (fixed thresholds, adjusted for the chosen city)
| Metric | Advisory | Warning | Severe |
|---|---|---|---|
| AQI (US EPA) | ≥ 101 (unhealthy for sensitive groups) | ≥ 151 (unhealthy) | ≥ 201 very unhealthy / ≥ 301 hazardous |
| Temperature | ≥ 38 °C or ≤ 5 °C | ≥ 42 °C or ≤ 2 °C | ≥ 45 °C or ≤ 0 °C |
| Precipitation | rain prob ≥ 70 % | ≥ 7.6 mm/h (heavy) or ≥ 30 mm in 24 h | ≥ 50 mm in 24 h (flooding risk) |
| Humidity | ≥ 85 % with temp ≥ 30 °C (heat stress) or ≤ 20 % | heat index ≥ 41 °C | heat index ≥ 54 °C |
| UV Index (WHO) | ≥ 6 (high) | ≥ 8 (very high) | ≥ 11 (extreme) |
| Wind | ≥ 39 km/h | ≥ 50 km/h | ≥ 62 km/h (gale) |

### 2.9 Logs (all stored as Hopsworks feature groups)
| Feature group | Columns |
|---|---|
| `forecast_ledger` | run_id, forecast_time, target_time, horizon_h, metric, forecast, model_name, model_version |
| `agent_call_log` | call_id, run_id, agent, provider, model, prompt, response, latency_ms, status (ok/error/fallback), error, timestamp |
| *failure log* | a filtered view of `agent_call_log` where status ≠ ok, as the brief asks |
| `drift_log` | timestamp, metric/feature, drift_type (data/model), score, threshold, drifted, action_taken |
| `alerts` | run_id, timestamp, metric, level, rule, audience, message, generated_by (llm/template) |
| `weather_reports` | timestamp, trigger (daily/alert), report_text, generated_by |
| `agent_state` | run_id, timestamp, state_json |
| `training_runs` | run_id, metric, model, rmse, mae, r2, promoted, reason |

**Hopsworks note:** on the free tier, offline writes go through a materialization job and can take a few minutes to become readable. The hourly workflow therefore passes freshly computed features **directly in memory** to the agents in the same job, instead of reading them back straight away.

---

## 3. Repository structure
```
AgentWeather/
├── agentweather/
│   ├── config.py               # city, coordinates, timezone, thresholds, feature lists
│   ├── sources/                # openmeteo.py, openweather.py, aqicn.py (retries + timeouts)
│   ├── features/               # aqi_calc.py (EPA), fusion.py, impute.py, engineering.py
│   ├── store/                  # hopsworks_store.py + local_store.py (parquet, for offline dev/tests)
│   ├── training/               # models/ (naive, sarimax, sklearn, lstm), evaluate.py, registry.py, explain.py
│   ├── agents/                 # state.py, graph.py, forecast.py, alert.py, report.py, drift.py, rules.py, llm.py
│   └── monitoring/             # drift metrics (PSI/KS), forecast-vs-actual scoring
├── scripts/
│   ├── backfill.py             # historical data → same feature pipeline → Hopsworks
│   ├── feature_pipeline.py     # hourly ingestion
│   ├── train.py                # daily / on-drift training
│   └── run_agents.py           # runs the LangGraph graph
├── app/streamlit_app.py        # dashboard (multi-page)
├── notebooks/01_eda.ipynb      # EDA per metric
├── .github/workflows/
│   ├── hourly.yml              # cron "15 * * * *": feature_pipeline → run_agents
│   └── train.yml               # cron daily + workflow_dispatch (drift trigger)
├── tests/                      # unit tests: AQI calc, imputation, rules, fallbacks, PSI
├── reports/REPORT.md           # final report (+ figures/)
├── requirements.txt / .env.example / README.md
```
The **storage layer is abstract**: `local_store` (parquet files) lets everything run and be tested on your machine without Hopsworks, and production uses `hopsworks_store`.

---

## 4. GitHub Actions
- **`hourly.yml`** runs at minute 15 of every hour (GitHub cron can be delayed 5–20 min, and that's fine). Steps: Python 3.11 with pip cache, then `feature_pipeline.py`, then `run_agents.py`. Expected time is about 3–5 min.
- **`train.yml`** runs daily at 00:30 UTC, and also on `workflow_dispatch` when the Drift Agent triggers it. The workflow's `GITHUB_TOKEN` with `actions: write` permission is allowed to trigger `workflow_dispatch`, so no personal token is needed. Expected time is about 10–25 min, which is well under the 6 h limit.
- `concurrency` groups stop two runs overlapping.
- **Caveat:** GitHub turns off scheduled workflows on a repo with no activity for 60 days. That won't matter during the internship, but it's worth noting in the README.

---

## 5. Dashboard (Streamlit Community Cloud), styled like a weather report
1. **Today's Forecast:** a header with the city and current conditions, six metric cards (now → next 24 h, with min/max), 24 h charts for each metric (AQI bands coloured by EPA category, wind-direction arrows, a rain probability bar), and the **news-style report**.
2. **Agent Activity:** current alerts by audience (public / sensitive / outdoor workers) with severity colours, a timeline of agent runs, and recent reports.
3. **Model Insights:** a model comparison table (all models vs the naive baseline, RMSE/MAE/R² per metric), the current champions, SHAP summary plots and a LIME explanation of the latest forecast.
4. **EDA:** distributions, daily and seasonal patterns, correlations and missing-data stats for each metric.
5. **Monitoring:** drift events and PSI scores over time, live forecast error vs validation error, the **failed LLM calls** table, LLM latency and success rate.

Data is read from Hopsworks with `st.cache_data(ttl=600)` so the page stays quick.

---

## 6. Phases (in order, fastest path)
| # | Phase | Output |
|---|---|---|
| 0 | Setup | repo skeleton, config, `.env.example`, requirements, check every API key and the Hopsworks connection |
| 1 | Data layer | source clients, EPA AQI calculator, fusion, imputation, feature engineering, unit tests |
| 2 | Backfill | about 2 years of hourly history (~17k rows) in Hopsworks |
| 3 | Hourly pipeline + **CI live early** | `hourly.yml` running, so live data and later ledger entries start building up as soon as possible |
| 4 | EDA | notebook + saved figures |
| 5 | Training | 4 model families + baseline, evaluation, registry with the promotion rule, SHAP/LIME, `train.yml` |
| 6 | Agents | LangGraph graph, the 4 agents, rules, LLM fallback chain, all logs, retrain trigger |
| 7 | Dashboard | Streamlit app deployed on Community Cloud |
| 8 | Report + polish | REPORT.md (sources, imputation, model choices, issues & fixes, alert quality, drift detection, LLM failures), README |

Model drift can only be measured once real forecasts have been matched to actual values (at least 24 h after a forecast), so **the automation should go live as early as possible** and the report written after it has run for several days.

**How we'll test it:**
- unit tests for each component
- a full local run with `local_store`
- a forced-drift test that injects shifted data to confirm the retrain trigger fires
- a forced-LLM-failure test (bad key) to confirm the fallbacks and the failure log work

---

## 7. Decisions needed from you before I start
1. **City.** Lahore or Karachi would give interesting AQI behaviour, but you choose.
2. **Repo name / GitHub username**, and confirmation that the repo can be **public** (needed for free Actions minutes and Streamlit Cloud).
3. **Deep learning framework:** I suggest **PyTorch (CPU)**. TensorFlow also works.
4. Should I include **Gemini** as a second LLM provider in the fallback chain? It's optional; Groq + template already meets the brief.

---

## 8. Decisions confirmed + changes for "no local training"

**Confirmed:** city = **Karachi** (24.8607 N, 67.0011 E, `Asia/Karachi`, UTC+5), PyTorch, no Gemini for now, public repo.
**Repo name:** `agentweather-karachi` (descriptive, lowercase, easy to put in a URL, and it says what and where).

**Training happens on Colab or CI, never on your PC.** All training code lives in one script, `scripts/train.py`, and runs in two places:

| Where | What runs there | Why |
|---|---|---|
| **Google Colab** (free GPU/CPU) | `notebooks/02_train_colab.ipynb` clones the repo, loads secrets from Colab Secrets, runs `scripts/train.py`. Used for the **first full training** (incl. LSTM on GPU), SHAP/LIME and any experiments. | Your PC can't train; Colab has a free GPU. |
| **GitHub Actions** (free CPU runner) | `train.yml`, daily and on drift. Runs the same script in `--mode ci` (Ridge, Random Forest, SARIMAX and a small CPU LSTM on a capped window). | The brief requires automated daily and drift-triggered training. Colab can't be triggered automatically, so CI has to do it. |

- Colab sessions are temporary, so the notebook only reads from and writes to Hopsworks (features in, models + metrics out). Nothing important is stored in Colab.
- If the CI LSTM turns out too slow, CI keeps the champion LSTM from Colab and only retrains the lighter models. That's decided from measured run times.
- **On your PC** only light work runs: the data pipeline, backfill, unit tests, the agents and the dashboard (no model training or model inference beyond loading a saved model for a quick test; if even that is too heavy, we do it on Colab).

Build order is unchanged (phases 0 to 8).

## 9. Changes found during setup
- **AQICN:** its only Karachi station (US Consulate) last reported in March 2025, and its coordinate search returns a station in India. Readings are accepted only if within 100 km and under 6 h old, so AQI effectively comes from OpenWeather, then Open-Meteo.
- **Groq:** the planned Llama models are not available. LLM chain is now `openai/gpt-oss-120b` → `openai/gpt-oss-20b` → template.
- **Hopsworks:** account is on the `eu-west.cloud.hopsworks.ai` host (`HOPSWORKS_HOST`).
- **AQI averaging:** single-hour conversion gave sharp spikes, so OpenWeather AQI now uses EPA NowCast (PM) and 8 h means (O3, CO). It still correlates only about 0.49 with Open-Meteo's AQI; about 4% of backfill hours fall back to Open-Meteo.
- **Hopsworks writes:** two separate problems. (1) Early jobs failed with a Kubernetes timeout inside Hopsworks (temporary). (2) Updating rows of a timestamp-keyed Hudi table crashes (`Instant cannot be cast to Long`), so timestamp-keyed tables now use an integer `ts` (Unix seconds) primary key; insert + update verified 10 Dec 2026.
- **Hopsworks CPU quota:** the free tier allows 6 CPUs per project; write jobs started together are rejected, so all writes wait for their job and run one at a time.
- **Data-drift thresholds:** PSI > 0.2 on 3+ features fired in 50% of 50 backtested weeks (AQI alone in 98%), so each feature now has its own limit (about the weekly 95th percentile) and action needs 2+ features (2% of past weeks).
- **Dashboard:** replaced Streamlit with a Next.js site on Vercel (free Hobby plan) for a responsive, always-awake page. The hourly job publishes `dashboard.json` to the `data` branch; the site only reads that file. LIME was dropped: SHAP covers the explainability requirement.

- Hopsworks free budget is $10/month and was exhausted on 20 Dec 2026. Scheduled jobs now use a working copy on the `store` branch; `sync.yml` writes it to Hopsworks once a day, with statistics off.
