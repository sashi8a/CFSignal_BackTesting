# CFSignal Backtesting

`cfsignal-backtesting` is a modular research scaffold for testing how energy-related forecasts can drive investable allocation strategies. The package keeps forecasting, strategy logic, and backtesting separate so you can replace your model without rewriting the portfolio engine.

## What is included

- A typed Python package with distinct `data`, `forecasting`, `strategy`, `backtest`, `evaluation`, and `experiments` modules.
- A Europe-first demo data adapter that generates synthetic wind/solar capacity-factor and ETF proxy data.
- Baseline forecasting models with a shared `fit / predict / save / load` contract.
- Starter strategies including buy-and-hold, equal-weight, signal-threshold, confidence-scaled, and momentum benchmark logic.
- A backtesting engine with rebalance lag, transaction costs, missing-data checks, and portfolio normalization.
- A config-driven experiment runner that saves run metadata, outputs, and metrics.
- Tests that cover contracts, backtest integrity, region adapters, and reproducibility.

## Project structure

```text
src/cfsignal_backtesting/
  backtest/
  config/
  data/
  evaluation/
  experiments/
  forecasting/
  io/
  regions/
  strategy/
tests/
configs/
docs/
```

## Quickstart

1. Create and activate a virtual environment.
2. Install the package in editable mode:

```bash
python3 -m pip install -e .[dev]
```

3. Run the demo experiment:

```bash
python3 -m cfsignal_backtesting --config configs/europe_demo.yaml
```

4. Run tests:

```bash
pytest
```

## Dashboard

Install the visualization dependency:

```bash
python3 -m pip install -e .[viz]
```

Launch the dashboard for a saved run:

```bash
python3 -m cfsignal_backtesting.dashboard --run runs/europe_real_solar_20260423T022221971989Z
```

The dashboard reads saved run artifacts and renders interactive signal, weights, and performance views for one run at a time.

## Colab notebook

A notebook-first path is available at [notebooks/colab_bare_strategy.ipynb](/Users/sashi_ayyalasomayajula/Documents/CFSignal_BackTesting/notebooks/colab_bare_strategy.ipynb).

It is designed for a minimal workflow in Colab:
- upload the forecast, historical CFR, and market CSV files
- run one bare climate-signal strategy against market proxies
- inspect metrics and Plotly charts directly in the notebook

The notebook uses the helper API in [src/cfsignal_backtesting/colab.py](/Users/sashi_ayyalasomayajula/Documents/CFSignal_BackTesting/src/cfsignal_backtesting/colab.py), so the notebook logic is not duplicated or isolated from the repo.

## Research workflow

1. Load region-specific historical data through a region adapter.
2. Standardize the modeling target and features.
3. Generate walk-forward forecasts from any forecasting model that implements the shared interface.
4. Convert those forecasts into weights using a strategy class.
5. Simulate execution with costs and rebalance lag.
6. Evaluate forecast skill and investment performance separately.

## Extending the platform

- Add real Europe data by implementing a new data loader or replacing the demo adapter internals.
- Swap in your LSTM or future model by subclassing `ForecastModel`.
- Add ERCOT or Texas later by creating a new region adapter and config.
- Add new strategies without changing the forecasting interface.

## Notes

The default dataset is synthetic and exists to validate architecture and workflow. It is not suitable for real financial conclusions, but it gives you a safe starting point for plugging in real energy and market data later.
