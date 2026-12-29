# AgentWeather: Project Report

**Muhammad Umar** · 10Pearls SHINE Internship, Cohort 10 · 29 December 2026

- Live dashboard: https://agent-weather-karachi.vercel.app/
- Code: https://github.com/Muhammad-Umar26/AgentWeather-Karachi

## 1. In short

I built a system that forecasts six weather and air-quality measures for Karachi, 24 hours ahead. It collects data, retrains its models, raises alerts and writes a weather report without anyone pressing a button. It uses only free services.

It mostly works. In live use, temperature, humidity and wind forecasts beat a simple "same as this time yesterday" guess. Air quality doesn't yet. The biggest problem was not a model at all: I used up the Feature Store's free compute budget and the pipeline stopped for more than a week.

## 2. Data

### Sources

| Source | Used for | What I found |
|---|---|---|
| Open-Meteo | Temperature, humidity, rain, UV, wind; backup for air quality | No key needed and has full history |
| OpenWeather | Main source for air quality; backup for weather | Gives pollutant levels, so I calculate the US AQI myself |
| AQICN | Live station air quality | Karachi's only station last reported in March 2025, so it is effectively unused |

Each hour has one record. For each measure the first source with a value wins, and the record notes which one it was. I chose sources that have history as the main ones, so the models train and predict on the same kind of data. Raw values from every source are kept separately.

The dataset has 17,953 hourly records, from 11 December 2024 to 29 December 2026.

### Air quality calculation

I convert pollutant levels to the US EPA AQI (pre-2024 PM2.5 breakpoints, to match AQICN). Converting single hours gave sharp spikes, so I average as the EPA does: NowCast for particles and 8-hour means for ozone and carbon monoxide. Even so, OpenWeather and Open-Meteo only agree loosely (correlation about 0.49). Air quality is uncertain at the source, not just in my forecast.

### Missing values

I fill gaps in this order:

1. The next source in the priority list.
2. For gaps of up to 3 hours, interpolation over time.
3. The same hour on the previous day.
4. The average for that hour over the previous 14 days.

Filled values are flagged. Wind direction is converted to two components first, because averaging 359° and 1° as plain numbers gives 180°.

In practice the backup source did almost all the work. Air quality came from Open-Meteo in 1,105 hours (about 6%), and no record needed steps 2 to 4. Those steps are covered by unit tests.

### Exploration

The full analysis is in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb). The main points:

- Air quality is strongly seasonal. January averages about 165 and September about 43.
- The median AQI is 80, but it has reached 500.
- Air quality is worse when humidity, temperature and wind are low.
- Rain is rare. Most hours have none, which makes it hard to predict and easy to score well on by always saying "no rain".
- Temperature and UV follow a clear daily cycle.

Figures are in [reports/figures](reports/figures).

## 3. Models

### Setup

The inputs are the current values, earlier values (1, 3, 6 and 24 hours back), changes, rolling averages and time of day and year. The target is the value 24 hours later. I split by time: the oldest 85% to train and the newest 15% to test, with a gap between them so no future information leaks in.

I compared four kinds of model against a naive baseline (the value 24 hours before the time being predicted):

- **Statistical:** SARIMAX
- **Classical:** Ridge (logistic regression for rain chance) and Random Forest
- **Deep learning:** a small LSTM reading the previous 48 hours
- **"Delta" versions** of Ridge and Random Forest, which predict the change from now instead of the value

### First full training (Google Colab)

| Measure | Best model | RMSE | MAE | R² | Naive RMSE |
|---|---|---|---|---|---|
| Temperature (°C) | Random Forest (delta) | 0.99 | 0.72 | 0.92 | 1.06 |
| Humidity (%) | Random Forest | 11.17 | 7.78 | 0.74 | 12.44 |
| Rain amount (mm) | LSTM | 0.055 | 0.012 | 0.07 | 0.074 |
| Rain chance | Random Forest | 0.201 | 0.098 | 0.28 | 0.264 |
| UV index | Random Forest | 0.35 | 0.12 | 0.97 | 0.44 |
| Wind speed (km/h) | Ridge | 2.65 | 2.02 | 0.56 | 2.99 |
| Air quality (AQI) | Naive baseline | 18.93 | 11.96 | 0.80 | 18.93 |

Wind direction was off by 23.3° on average, against 25.2° for the naive guess. All scores for all models are in [reports/model_comparison.csv](reports/model_comparison.csv).

### What I took from it

- **Classical models won most of the time.** With two years of data, they did as well as or better than the LSTM and were much cheaper to run.
- **Air quality beat everyone at first.** No model did better than the naive guess. Later daily retraining promoted an LSTM (RMSE 19.17, R² 0.80). That score is on a different time window, so it can't be compared directly with the table.
- **Rain amount is weak.** An R² of 0.07 means it explains very little. The rain chance is the more useful number.
- **SARIMAX was the weakest family,** especially for temperature and air quality.

A new model replaces the current one only if it scores better on the same test window. Over 22 training runs this happened 27 times across all measures.

### Explanations

I used SHAP on the Random Forest models. For temperature, humidity, air quality, UV and wind speed, the inputs that matter most are mainly the current value and its recent average. In other words, the models lean heavily on "things stay similar", which is also why the naive guess is so hard to beat. The temperature delta model relies on how much temperature changed since yesterday. Rain depends on how much temperature has varied, recent rain and the time of year.

I planned to use LIME too but dropped it, since SHAP already covered the requirement.

## 4. The agents

One LangGraph graph runs the Forecast, Alert, Drift and Weather Report agents, with shared state saved between runs. Each forecast, alert, LLM call and drift check is logged.

The Alert Agent does not let the LLM decide anything. Fixed thresholds decide whether there is a hazard, and the LLM only writes the message for three audiences: the public, sensitive groups and outdoor workers. If the LLM fails, a second model is tried, then a fixed template.

## 5. Performance in live use

The figures below come from 10 to 29 December 2026 and include the gap caused by the outage.

### Forecast error

Average error (MAE) over 262 forecast hours, compared with the naive guess for the same hours:

| Measure | My forecast | Naive guess |
|---|---|---|
| Temperature (°C) | **1.09** | 1.16 |
| Humidity (%) | **12.6** | 15.5 |
| Wind speed (km/h) | **2.03** | 2.72 |
| Wind direction (°) | **51** | 58 |
| UV index | 0.029 | 0.028 |
| Rain chance | 0.030 | 0.031 |
| Rain amount (mm) | 0.006 | 0.004 |
| Air quality (AQI) | 30.8 | **28.0** |

UV and rain are close to a tie, in a period with almost no rain. Air quality is worse than guessing, and live error (30.8) is far above what testing suggested. This is the first thing I would work on next.

### Alert quality

Only air-quality alerts fired, which makes sense for a Karachi winter. There were six alert events, each with three messages. Five could be checked against what happened:

| Date | Level | Forecast peak | Observed peak | Result |
|---|---|---|---|---|
| 13 Dec | Warning | 155 | 161 | Correct |
| 13 Dec | Warning | 160 | 110 | Too strong (advisory level) |
| 15 Dec | Advisory | 127 | 113 | Correct |
| 16 Dec | Advisory | 107 | 104 | Correct |
| 17 Dec | Warning | 164 | 127 | Too strong (advisory level) |

So none of the five was a false alarm, but two warnings should have been advisories. "Observed" means my own calculated AQI, not an official monitor. I haven't measured hazards that happened without an alert.

The wording has one fault I found while reviewing: a message called an AQI of 126.6 "moderate", when that range is "unhealthy for sensitive groups". The numbers come from the rules, but the LLM chose the category word. I fixed this on 29 December: the prompt now includes the EPA category name and tells the LLM to use only that one. The website also stops reusing alert wording older than 24 hours.

### LLM calls

| Measure | Value |
|---|---|
| Logged calls | 21 (6 alerts, 15 reports) |
| Failed calls | 0 |
| Average response time | 0.78 s |
| Slowest | 0.98 s |

No call failed, so the fallback chain was never needed in live use. It is tested with simulated failures. The sample is small, and calls from runs that failed to save are not in it.

### Drift detection

The Drift Agent checks two things. **Data drift** compares the last week's readings with the same season in earlier data, using PSI. **Model drift** flags a measure when recent error is more than 1.5 times its test error.

Over 22 checks it started retraining 13 times, and skipped 7 more because one had run within 12 hours. Most flags were model drift in air quality, wind, humidity and temperature.

That is too often. My first data-drift threshold (the textbook PSI of 0.2) would have fired in half of all past weeks, so I set a separate limit for each measure from history. The model-drift rule still needs the same treatment: some flags were only just over the line, and daily training already covers routine updates.

## 6. Problems and fixes

| Problem | What I did |
|---|---|
| Hopsworks crashed when updating rows keyed on a timestamp | Used a whole-number time key |
| Write jobs started together were rejected, while GitHub still showed success | Made each write wait and run one at a time |
| The forecast log collected duplicate rows | Keyed each row on the time being forecast |
| SARIMAX gave wild results when fitted on 90 days with a yearly cycle | Fitted it on all the training data |
| Single-hour AQI values spiked | Used EPA averaging |
| The planned Groq models were no longer available | Switched to `gpt-oss-120b`, then `gpt-oss-20b` |
| Data drift fired constantly | Set limits from past weeks and required two measures |
| The first dashboard (Streamlit) looked too plain | Rebuilt it in Next.js on Vercel |
| A `.gitignore` rule hid the Models page, so it showed "404" online | Limited the rule to the top folder |
| One incomplete OpenWeather reading showed an AQI of 48 instead of about 71 | Use the backup source when there is no particle average |
| GitHub runs "hourly" jobs only a few times a day | The pipeline now fills any gap on its next run |

### The budget outage

This was the most serious one. Hopsworks' free plan allows $10 of compute a month. My pipeline started many jobs on every run, plus a statistics job for each, and I did not check what they cost. The budget ran out on 20 December and writes were refused.

The error emails only said the job had failed. Finding the cause took the job logs, which showed "exceeded quota: frozen", and then the account's warning emails. A job that had hung for days confused things at first.

The fix:

- The hourly job now works from a copy of the data kept on a separate branch of the repository.
- One daily job copies new rows to Hopsworks.
- Statistics jobs are off.
- Stuck jobs are stopped automatically.

This cuts write jobs from about 100 a day to at most 9. What I learned: check the limits of a free service before designing around it, and watch usage from the first day.

## 7. Limits and next steps

- **The Feature Store is updated daily, not hourly.** This differs from the brief and is a result of the free budget.
- **The new daily sync has not run yet,** because the budget had not reset when this was written. Until it does, training uses data up to 20 December.
- **Air quality** needs better inputs, such as wind from the surrounding area or a reliable local monitor.
- **Model-drift limits** should be set from history.
- **One city and under three weeks** of winter use are too little to judge heat, rain or wind alerts.
