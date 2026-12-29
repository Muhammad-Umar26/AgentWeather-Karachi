# AgentWeather: Karachi

A 24-hour weather and air-quality forecast for Karachi that runs by itself. It collects data, predicts, raises alerts, writes a short weather report and checks whether its own models are slipping.

**Live site: [agent-weather-karachi.vercel.app](https://agent-weather-karachi.vercel.app/)**

![The AgentWeather dashboard](docs/dashboard.png)

## What it forecasts

Air quality (US AQI), temperature, rain (amount and chance), humidity, UV index and wind (speed and direction), each for the next 24 hours.

## How it works

```mermaid
flowchart LR
    A[Open-Meteo<br/>OpenWeather<br/>AQICN] --> B[Hourly pipeline]
    B --> C[(Working copy<br/>store branch)]
    C -->|once a day| D[(Hopsworks<br/>Feature Store)]
    D --> E[Daily training]
    E --> F[(Model Registry)]
    F --> G[LangGraph agents]
    B --> G
    G --> C
    G --> H[dashboard.json<br/>data branch]
    H --> I[Website on Vercel]
```

1. **Collect.** A GitHub Actions job pulls new readings, fills gaps and builds features.
2. **Predict.** The best model for each metric is loaded from the Hopsworks Model Registry.
3. **Reason.** Four agents share one LangGraph graph:
   - **Forecast** makes the 24-hour forecast and records it.
   - **Alert** uses fixed rules to decide whether something is hazardous. An LLM only words the message.
   - **Weather Report** writes a daily news-style summary.
   - **Drift** watches for changes in the data and in forecast error, and can start retraining.
4. **Retrain.** Every day, several model types compete. A new one replaces the current one only if it scores better on the same validation data.
5. **Show.** The website reads a single JSON file, so visitors never wait on a database and no keys reach the browser.

Why is there a "working copy"? Hopsworks' free plan has a monthly compute budget, and writing to it every hour used it up. The hourly job now writes to a branch of this repository, and one daily job copies the new rows to the Feature Store.

## Built with

Python, pandas, scikit-learn, PyTorch, statsmodels, SHAP, LangGraph, Groq, Hopsworks, GitHub Actions, Next.js, React, Recharts and Tailwind CSS. Everything runs on free tiers.

## Run it on your machine

You need Python 3.12 and Node 20 or newer.

```bash
git clone https://github.com/Muhammad-Umar26/AgentWeather-Karachi.git
cd AgentWeather-Karachi
pip install -r requirements-agents.txt
cp .env.example .env      # then add your own keys
```

With `STORE=local` (the default) everything is kept in local files, so Hopsworks isn't needed.

```bash
python scripts/backfill.py            # two years of history
pip install -r requirements-train.txt
python scripts/train.py --mode ci     # train the models (heavy; Colab works well)
python scripts/feature_pipeline.py    # latest readings
python scripts/run_agents.py          # forecast, alerts, report, drift
python scripts/export_snapshot.py     # data file for the website
cd web && npm install && npm run dev
```

Tests: `python -m pytest`

To train on Google Colab, open [notebooks/02_train_colab.ipynb](notebooks/02_train_colab.ipynb).

## Automation

| Workflow | When | What it does |
|---|---|---|
| `hourly.yml` | Hourly (GitHub often runs it less often) | Collects data, runs the agents, publishes the website data |
| `train.yml` | Daily, and when drift is found | Trains and compares models |
| `sync.yml` | Daily | Copies new rows to the Feature Store |

Repository secrets needed: `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `GROQ_API_KEY`, `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `HOPSWORKS_HOST`.

## Folders

| Path | Contents |
|---|---|
| `agentweather/` | Data sources, features, storage, training and agents |
| `scripts/` | The commands the workflows run |
| `web/` | The website |
| `notebooks/` | Data exploration and Colab training |
| `reports/` | Model scores and figures |
| `tests/` | Unit tests |

## Results and limits

Scores, alert accuracy and the problems met along the way are in the [project report](REPORT.md). The short version: most metrics beat a "same as yesterday" guess, and air quality is the hard one.

This is a learning project. For safety decisions, follow official warnings.

## Credits

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Air pollution data by [OpenWeather](https://openweathermap.org/). Built during the 10Pearls SHINE Internship, Cohort 10.
