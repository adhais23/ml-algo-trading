# Machine Learning for Algorithmic Trading

An educational collection of Jupyter notebooks, organised like the chapters
of a book. It walks through the full workflow of using machine learning for
algorithmic trading: sourcing market and alternative data, engineering
features, building predictive models (from linear regression to deep learning
and deep reinforcement learning), and designing and backtesting trading
strategies based on those predictions.

**Everything here is educational.** The notebooks simulate trading on
historical data. They place no real orders, connect to no broker, and are not
financial advice.

## Open in Colab

No install needed — open any notebook straight in Google Colab (free, runs in
the browser, works from a phone):

- [01 · Market data](https://colab.research.google.com/github/adhais23/ml-algo-trading/blob/main/notebooks/01_market_data.ipynb)
- [02 · Alternative data (SEC EDGAR)](https://colab.research.google.com/github/adhais23/ml-algo-trading/blob/main/notebooks/02_alternative_data_sec.ipynb)
- [03 · Feature engineering](https://colab.research.google.com/github/adhais23/ml-algo-trading/blob/main/notebooks/03_feature_engineering.ipynb)
- [04 · Baseline models](https://colab.research.google.com/github/adhais23/ml-algo-trading/blob/main/notebooks/04_baseline_models.ipynb)
- [05 · Time-series ML](https://colab.research.google.com/github/adhais23/ml-algo-trading/blob/main/notebooks/05_time_series_ml.ipynb)
- [06 · Sentiment NLP](https://colab.research.google.com/github/adhais23/ml-algo-trading/blob/main/notebooks/06_sentiment_nlp.ipynb)
- [07 · Deep learning forecasting](https://colab.research.google.com/github/adhais23/ml-algo-trading/blob/main/notebooks/07_deep_learning_forecasting.ipynb)
- [08 · Strategy backtesting](https://colab.research.google.com/github/adhais23/ml-algo-trading/blob/main/notebooks/08_strategy_backtesting.ipynb)
- [09 · Synthetic data](https://colab.research.google.com/github/adhais23/ml-algo-trading/blob/main/notebooks/09_synthetic_data.ipynb)
- [10 · Deep RL trading agent](https://colab.research.google.com/github/adhais23/ml-algo-trading/blob/main/notebooks/10_deep_rl_trading_agent.ipynb)

## Chapter map

| # | Notebook | What you will learn |
|---|----------|---------------------|
| 1 | `01_market_data.ipynb` | Fetching OHLCV data (yfinance + other free sources), cleaning, resampling, basic visualisation |
| 2 | `02_alternative_data_sec.ipynb` | Alternative data: SEC EDGAR filings (public, no key) and financial news, simple text parsing |
| 3 | `03_feature_engineering.ipynb` | Price features (returns, momentum, volatility, hand-built technical indicators), cross-sectional features, look-ahead-free targets |
| 4 | `04_baseline_models.ipynb` | Baseline models: Ridge/Lasso, Random Forest, Gradient Boosting; walk-forward validation |
| 5 | `05_time_series_ml.ipynb` | Correct time-series validation, ARIMA baselines, feature importance |
| 6 | `06_sentiment_nlp.ipynb` | Sentiment analysis of financial news: lexicon methods, VADER, and transformer models (FinBERT, with lexicon fallback) |
| 7 | `07_deep_learning_forecasting.ipynb` | MLP, LSTM/GRU, 1D CNN, and a small Transformer for forecasting (TensorFlow/Keras) |
| 8 | `08_strategy_backtesting.ipynb` | Turning predictions into long/short signals, vectorised backtests, transaction costs and slippage, Sharpe / Sortino / max drawdown / Calmar, buy-and-hold comparison |
| 9 | `09_synthetic_data.ipynb` | Synthetic stock data: block bootstrap, geometric Brownian motion simulation, a small GAN sketch for training augmentation |
| 10 | `10_deep_rl_trading_agent.ipynb` | A deep reinforcement learning trading agent: a self-built trading environment and a DQN agent (TensorFlow), evaluated against buy-and-hold |

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/adhais23/ml-algo-trading.git
cd ml-algo-trading
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name ml-algo-trading
```

## Running the notebooks

```bash
jupyter lab                      # or: jupyter notebook
```

Open the notebooks in order (`notebooks/01_...` through `notebooks/10_...`)
and run them top to bottom. Every notebook is designed to finish in a few
minutes: small datasets, few epochs, limited samples.

To execute a notebook non-interactively:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_market_data.ipynb
```

## Data: real when possible, synthetic when not

Each notebook tries to fetch real data first (Yahoo Finance via `yfinance`,
SEC EDGAR's public JSON APIs, free news RSS feeds). If the download fails —
no internet, a blocked host, a missing library — the notebook automatically
falls back to seeded synthetic data generated on the spot, and says so in its
output. That way every notebook runs end-to-end anywhere, with no API key and
no paid service. Downloaded data is cached under `data/`.

## Project layout

```
ml-algo-trading/
├── README.md
├── requirements.txt
├── data/                  # cached downloads (starts with only .gitkeep)
├── notebooks/
│   ├── 01_market_data.ipynb
│   ├── 02_alternative_data_sec.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_baseline_models.ipynb
│   ├── 05_time_series_ml.ipynb
│   ├── 06_sentiment_nlp.ipynb
│   ├── 07_deep_learning_forecasting.ipynb
│   ├── 08_strategy_backtesting.ipynb
│   ├── 09_synthetic_data.ipynb
│   └── 10_deep_rl_trading_agent.ipynb
```

## Inspiration and references

This project was inspired by Stefan Jansen's book *Machine Learning for
Trading* (3rd edition) and its companion repository,
https://github.com/stefan-jansen/machine-learning-for-trading (MIT licence).

All notebooks in this project were written originally for teaching — they are
not copies of that repository's text or code. The scope differs deliberately:
this is a compact 10-chapter course built on pandas and TensorFlow, while the
original repository is much larger (27 chapters plus 9 case studies) and its
3rd edition uses Polars and PyTorch (with Docker) instead.

## Notes and limitations

- Markets are noisy and non-stationary. A model that backtests well on one
  period can fail on the next; the notebooks stress walk-forward validation
  and out-of-sample testing for exactly this reason.
- Backtests here use simple vectorised execution with flat transaction costs
  and slippage assumptions. Real trading involves order books, latency,
  partial fills, and market impact that these notebooks do not model.
- All text and code in this project was written originally for teaching.
  Where a public dataset or API is used, it is cited in the notebook.
