# Almgren–Chriss Optimal Execution Model

This project implements the Almgren–Chriss optimal liquidation schedule and a
Streamlit interface for exploring its behavior with recent Yahoo Finance market
data. It includes trajectory visualization, a synthetic order book, execution
backtesting, implementation shortfall, and downloadable results.

A JavaScript version of the optimal schedule runs in the browser, on recent Yahoo Finance prices, at [varunbudati.com/projects/almgren-chriss](https://varunbudati.com/projects/almgren-chriss).

The repository also contains a `QLearningAgent` scaffold inspired by
Hendricks and Wilcox's reinforcement-learning extension to the
Almgren–Chriss framework. No policy is currently trained: the application uses
the neutral action (`1.0`) as a baseline consistency check, so it does not claim
an RL performance improvement.

## Features

- Almgren–Chriss liquidation schedules, including the risk-neutral TWAP limit
- Recent 5-minute market data from Yahoo Finance
- Synthetic order-book visualization and execution backtesting
- Baseline-versus-analytical schedule consistency plots
- Implementation-shortfall and average-execution-price metrics
- CSV result downloads
- Q-learning state/action/update scaffold for future experimentation

## Requirements

- Python 3.8+
- Streamlit
- yfinance
- pandas
- NumPy
- Matplotlib

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run Improved_Model.py
```

Yahoo Finance only provides intraday data for recent date ranges. If the app
shows no data, choose a valid ticker and a shorter, recent range.

## Model parameters

- **σ (volatility):** market-price volatility
- **η (temporary impact):** temporary price-impact parameter
- **λ (risk aversion):** trade-off between expected cost and execution risk
- **T (time horizon):** liquidation period
- **X (trade size):** total shares to sell

## Current limitations

- The order book is synthetic because free Yahoo Finance data does not include
  level-two quotes.
- Execution price does not respond dynamically to the submitted trade size.
  Consequently, the simulation does not model endogenous market impact—the
  central friction the Almgren–Chriss model is designed to balance.
- The Q-learning scaffold is not trained and its `update` method is not called
  by the application. The neutral policy deliberately reproduces the analytical
  schedule as a consistency check, not as an enhanced strategy.
- Results are educational examples, not investment advice.
