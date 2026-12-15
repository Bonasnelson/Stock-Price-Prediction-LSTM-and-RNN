# Stock price prediction with RNN and LSTM

Forecasting Apple (AAPL) daily prices with recurrent neural networks and technical
indicators, using Keras and TensorFlow.

**Result: none of the networks beats "tomorrow's price equals today's" by more than
noise.** A chart of predicted prices looks accurate, but the simple guess looks just as
accurate. Forecasting how large the next move will be works better, but the gain comes
from the extra inputs, not from the network: a linear model with the same indicators does
as well as the LSTM (see [Volatility](#volatility)). This is a learning project, not
trading or investment advice.

## Results

Next-day forecasts over 731 trading days, January 2024 to November 2026. Network results
are averages over five random seeds.

| Forecast | MAE, log return | MAE, price (USD) | Direction right | MAE change vs naive (95% interval) |
|---|---|---|---|---|
| Naive (no change) | 0.011710 | 2.818 | n/a | 0 |
| Average training return | 0.011663 | 2.807 | 53.8% | -0.000048 (-0.000111 to 0.000011) |
| ARIMA(1,0,0) | 0.011695 | 2.814 | 52.1% | -0.000015 (-0.000101 to 0.000061) |
| RNN | 0.011707 | 2.817 | 51.3% | -0.000003 (-0.000094 to 0.000073) |
| LSTM | 0.011742 | 2.826 | 51.7% | 0.000032 (-0.000077 to 0.000149) |
| LSTM with indicators | 0.011708 | 2.817 | 51.5% | -0.000003 (-0.000086 to 0.000080) |

Lower is better. Every interval includes zero, so no difference is clear.

- **Up or down:** the classifier with indicators is right 51.8% of the time (95% interval
  48.3% to 55.3%). Always answering "up" is right 53.8% of the time.
- **20 days ahead:** generated sequences have a mean price error of 12.93 USD (RNN) and
  13.10 (LSTM), against 13.50 for a flat price. Adding the average training return each
  day gives 12.85, so the gain comes from the upward trend alone.

## Volatility

The same period, forecasting the next day's variance. The target is the squared overnight
return plus the Garman-Klass estimate from open, high, low and close. The score is QLIKE
(lower is better), which penalises forecasts that are too low and suits a noisy target.
Models with parameters are fitted before 2024, and each is rescaled by one factor measured
on training days. Network results are averages over five seeds.

| Forecast | QLIKE | Volatility error (% points) | QLIKE change vs HAR (95% interval) |
|---|---|---|---|
| Same as today | 0.792 | 0.638 | 0.325 (0.218 to 0.438) |
| 22-day average | 0.603 | 0.678 | 0.136 (0.049 to 0.233) |
| Weighted average (0.94) | 0.567 | 0.663 | 0.099 (0.034 to 0.178) |
| HAR | 0.467 | 0.624 | 0 |
| HAR with indicators | 0.418 | 0.576 | -0.050 (-0.090 to -0.010) |
| GARCH(1,1) | 0.531 | 0.607 | 0.063 (-0.005 to 0.160) |
| RNN | 0.461 | 0.620 | -0.006 (-0.029 to 0.017) |
| LSTM | 0.449 | 0.613 | -0.019 (-0.035 to -0.002) |
| LSTM with indicators | 0.416 | 0.557 | -0.051 (-0.098 to -0.014) |

- HAR is a linear model on the last day, week and month of variance, and is the hardest
  simple method to beat here. HAR with indicators adds the latest day's returns, volume
  and indicators, the same inputs as the LSTM with indicators.
- The LSTM with indicators does no better than that linear model: the difference is
  -0.002 (interval -0.020 to 0.014). The gain over HAR comes from the inputs, not from the
  network. The plain LSTM beats HAR by an interval that only just excludes zero, and is
  not better than the linear model with indicators.
- The linear model with indicators was added after the first test results had been seen.
  Its specification was fixed before it was run and nothing was tuned. Eight methods were
  compared with HAR without any adjustment for that.
- The LSTM sees 60 days of the inputs and the linear model only the latest day.
- The target is an estimate from four daily prices, not volatility measured from intraday
  data.

## Approach

- Daily prices from Yahoo Finance, 2010-01-01 to 2026-11-30, adjusted for splits and
  dividends.
- The models predict the next day's log return, not the price: test-period prices are far
  above anything in the training data.
- The window length (10, 30 or 60 days) and number of epochs are chosen by rolling
  validation on 2021, 2022 and 2023. The test period is not used for any choice.
- Scalers are fitted on training data only, and tests check that no feature or training
  value depends on later data.
- Indicators: moving averages, RSI, MACD, Bollinger bands, ATR, volume ratio and
  on-balance volume, written in pandas.

## Notebooks

| Notebook | Content |
|---|---|
| [01](notebooks/01_neural_network_basics.ipynb) | Neural network basics on a housing dataset |
| [02](notebooks/02_data.ipynb) | Download, data checks, stationarity |
| [03](notebooks/03_windows_and_baselines.ipynb) | Scaling, windows, naive and ARIMA forecasts |
| [04](notebooks/04_rnn.ipynb) | RNN and multi-day sequences |
| [05](notebooks/05_lstm.ipynb) | LSTM and multi-day sequences |
| [06](notebooks/06_multivariate_lstm.ipynb) | LSTM with indicators, return and up/down labels |
| [07](notebooks/07_volatility.ipynb) | Next-day variance: HAR, GARCH, linear model with indicators, RNN and LSTM |

## Run it

Tested with Python 3.12 on Windows (PowerShell commands below).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -e .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m jupyter lab
```

Run the notebooks in order; later ones read tables that earlier ones save in `results/`.
Training runs on the CPU and takes about fifteen minutes in total.

The first run downloads the prices into `data/`, which is not committed. Yahoo revises
adjusted prices over time and `yfinance` is an unofficial client, so a later download can
give slightly different numbers.

## Browse it in a browser

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Three pages: prices with the indicators the models use, the return forecasts against the
actual next close, and the volatility forecasts. It runs on your machine only and reads
the cached prices and `results/`; it trains nothing. The forecast lines need the daily
files in `results/` (`daily_returns.csv`, `daily_variance.csv`), which
`python -m stockpred.export` writes in about fifteen minutes by repeating the choices of
notebooks 03 to 07. Usage statistics are switched off in `.streamlit/config.toml`.

## Layout

```
src/stockpred/   data, features, windows, models, experiment, evaluate, volatility,
                 export (daily forecasts), browse and views (the app's tables and pages)
app/main.py      the Streamlit app
notebooks/       the seven stages above
tests/           leakage, windowing and indicator checks on synthetic data
results/         result tables written by the notebooks
docs/plan.md     project plan
```
