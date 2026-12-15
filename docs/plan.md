# Plan: AAPL price prediction with RNN and LSTM

Status: Done. Date: 2026-12-14. Results are in the [README](../README.md).

## Problem and outcome
Take AAPL daily data, train RNN and LSTM models, and report whether they beat a naive
guess. A price chart can look accurate while a model only repeats the previous close,
so the models predict the next day's log return and every result is shown next to the
naive one.

## Scope
In: neural network basics, data loading, feature scaling and windows, RNN, LSTM,
multivariate LSTM with technical indicators, evaluation.

Out: trading signals or backtests, live prediction, deployment, a web app, the other
projects in the series.

## Design
```
src/stockpred/   data, features, windows, models, experiment, evaluate
notebooks/       one per stage, calling the code in src/
tests/           leakage, windowing and indicator checks
data/            cached download, not committed
```

- **Data:** daily AAPL prices, 2010-01-01 to 2026-11-30, cached locally.
- **Split by date:** tune on 2010-2023 with rolling validation (2021, 2022, 2023), then
  test once on January 2024 to November 2026. Scalers are fitted on training data only.
- **Comparisons:** "tomorrow equals today", average training return, ARIMA, and "always
  up" for direction.
- **Metrics:** MAE, RMSE and direction accuracy, averaged over five seeds.
- **Indicators:** written in pandas with tests (moving averages, RSI, MACD, Bollinger
  bands, ATR, volume).
- **Stack:** Python 3.12, TensorFlow/Keras, NumPy, pandas, statsmodels, yfinance,
  matplotlib, Jupyter, pytest. `pandas-datareader` and `pandas_ta` are not used.

## Phases

| # | Deliverable | Verified by | Status |
|---|---|---|---|
| 1 | Environment with pinned versions | Imports work, tests run | Done |
| 2 | Neural network basics on a Keras example dataset | Notebook runs top to bottom | Done |
| 3 | Data download and checks | Row counts, gaps and duplicates reported | Done |
| 4 | Scaling, windows and naive comparisons | Tests show no future data leaks in | Done |
| 5 | RNN, with multi-day sequence generation | Scored against the comparisons | Done |
| 6 | LSTM, same setup | Same scores, side by side with the RNN | Done |
| 7 | Indicators and multivariate LSTM (next-day return and up/down) | Indicator tests, test-period results, README | Done |

## Risks
- Daily returns are close to unpredictable; weak results are reported as they are.
- `yfinance` is unofficial and can break, so the download is cached.

# Plan: volatility forecasting

Status: Done. Approved 2026-12-15. Results are in the [README](../README.md#volatility).

**Goal:** forecast the next trading day's variance and test whether a network beats simple methods.

- **Target:** squared overnight return plus the Garman-Klass estimate from open, high, low and close, modelled in logs.
- **Comparisons:** same as today, 22-day average, exponentially weighted average (0.94), HAR, GARCH(1,1) with the `arch` library.
- **Networks:** RNN and LSTM on past variance; LSTM with the indicators added.
- **Score:** QLIKE, plus the error in daily volatility percentage points.
- **Evaluation:** window chosen on 2021-2023 folds, test from 2024, 5 seeds, block bootstrap intervals.
- **Success:** a network beats HAR only if the interval for the difference excludes zero.
- **Added later (2026-12-15, at the user's request):** HAR with indicators, a linear model on the same inputs as the LSTM with indicators, to show whether the gain comes from the inputs or the network.
- **Limits:** the 2024-2026 returns had already been seen; no volatility setting is chosen from that period. The target is an estimate from daily prices.

| # | Deliverable | Verified by | Status |
|---|---|---|---|
| 1 | Variance estimate, comparisons and score | Tests, including leakage checks | Done |
| 2 | Notebook 07 and README results | Notebook runs top to bottom | Done |

# Plan: Streamlit app

Status: Built, awaiting merge. Approved 2026-12-15.

**Goal:** browse prices, indicators and forecasts in a browser, on the user's machine only.

- **Pages:** prices and indicators (date range, close with 10 and 50 day averages and Bollinger bands, RSI, MACD, volume); return forecasts (predicted against actual next close, scores, whether anything beats naive); volatility (forecast against estimated actual, QLIKE table).
- **Forecasts:** read from `results/daily_returns.csv` and `results/daily_variance.csv`, written once by `python -m stockpred.export`, which repeats the choices of notebooks 03 to 07. The app trains nothing.
- **Charts:** Altair (shipped with Streamlit). Network lines are averages over five seeds; the tables average the per-seed scores.
- **Tests:** table logic on synthetic data; the pages run with Streamlit's `AppTest`.
- **Out of scope:** forecasts beyond the data's end (30 November 2026), other tickers, training in the app, deployment.

| # | Deliverable | Verified by | Status |
|---|---|---|---|
| 1 | Daily forecast export | Tests on synthetic data, then one real run | Done |
| 2 | The three pages | AppTest, real data, server start | Done |
