"""Config-driven experiment runner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from cfsignal_backtesting.backtest.engine import BacktestResult, run_backtest
from cfsignal_backtesting.config.models import ExperimentConfig
from cfsignal_backtesting.evaluation.metrics import compute_forecast_metrics, compute_portfolio_metrics
from cfsignal_backtesting.forecasting.registry import build_forecast_model
from cfsignal_backtesting.forecasting.walk_forward import generate_walk_forward_forecasts
from cfsignal_backtesting.io.config_loader import load_experiment_config
from cfsignal_backtesting.regions.registry import get_region_adapter
from cfsignal_backtesting.strategy.registry import STRATEGIES, build_strategy


@dataclass(slots=True)
class ExperimentResult:
    config: ExperimentConfig
    forecasts: pd.DataFrame
    backtest_result: BacktestResult
    forecast_metrics: dict[str, float]
    portfolio_metrics: dict[str, float]
    run_directory: Path
    market_results: dict[str, dict[str, dict[str, float]]]


def _split_index(index: pd.DatetimeIndex, train_fraction: float, validation_fraction: float, test_fraction: float) -> dict[str, pd.DatetimeIndex]:
    total = len(index)
    train_end = int(total * train_fraction)
    validation_end = train_end + int(total * validation_fraction)
    test_end = validation_end + int(total * test_fraction)
    return {
        "train": index[:train_end],
        "validation": index[train_end:validation_end],
        "test": index[validation_end:test_end],
        "backtest": index[test_end:],
    }


def _make_run_directory(config: ExperimentConfig) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_directory = Path(config.run.output_root) / f"{config.run.run_name}_{timestamp}"
    run_directory.mkdir(parents=True, exist_ok=False)
    return run_directory


def _write_timeseries_csv(series: pd.Series, path: Path, value_name: str) -> None:
    frame = series.rename(value_name).rename_axis("date").reset_index()
    frame.to_csv(path, index=False)


def _write_frame_csv(frame: pd.DataFrame, path: Path, index_name: str = "date") -> None:
    output = frame.copy()
    output.index.name = index_name
    output.reset_index().to_csv(path, index=False)


def _build_external_forecasts(bundle, config: ExperimentConfig) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": bundle.features.index,
            "region": config.data.region,
            "horizon": config.model.horizon,
            "signal_name": config.model.signal_name,
            "predicted_value": bundle.features["predicted_value"].astype(float).to_numpy(),
            "confidence": bundle.features["confidence"].astype(float).to_numpy(),
        }
    )


def _select_backtest_window(bundle, forecasts: pd.DataFrame, config: ExperimentConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    forecast_index = pd.DatetimeIndex(forecasts["timestamp"])
    backtest_prices = bundle.prices.loc[bundle.prices.index.intersection(forecast_index)]
    backtest_forecasts = forecasts[forecasts["timestamp"].isin(backtest_prices.index)].copy()
    if config.split.backtest_start_date:
        start = pd.Timestamp(config.split.backtest_start_date)
        backtest_prices = backtest_prices.loc[backtest_prices.index >= start]
        backtest_forecasts = backtest_forecasts[backtest_forecasts["timestamp"] >= start]
    if config.split.backtest_end_date:
        end = pd.Timestamp(config.split.backtest_end_date)
        backtest_prices = backtest_prices.loc[backtest_prices.index <= end]
        backtest_forecasts = backtest_forecasts[backtest_forecasts["timestamp"] <= end]
    return backtest_prices, backtest_forecasts


def _run_strategy_for_prices(
    price_frame: pd.DataFrame,
    forecasts: pd.DataFrame,
    config: ExperimentConfig,
    strategy_name: str,
    strategy_params: dict,
) -> BacktestResult:
    strategy = build_strategy(strategy_name, strategy_params)
    raw_weights = strategy.generate_weights(forecasts, price_frame)
    rebalance_weights = raw_weights.resample(config.strategy.rebalance_frequency).last().reindex(price_frame.index, method="ffill")
    return run_backtest(
        prices=price_frame,
        weights=rebalance_weights,
        transaction_cost_bps=config.backtest.transaction_cost_bps,
        slippage_bps=config.backtest.slippage_bps,
        rebalance_lag=config.backtest.rebalance_lag,
        initial_capital=config.backtest.initial_capital,
    )


def _build_comparison_frame(
    asset: str,
    active_result: BacktestResult,
    buy_hold_result: BacktestResult,
    cash_result: BacktestResult,
    forecasts: pd.DataFrame,
    threshold: float | None,
) -> pd.DataFrame:
    signal_frame = forecasts[["timestamp", "predicted_value"]].copy()
    signal_frame["timestamp"] = pd.to_datetime(signal_frame["timestamp"])
    signal_frame = signal_frame.rename(columns={"timestamp": "date", "predicted_value": "predicted_value"})
    signal_frame = signal_frame.drop_duplicates(subset="date").set_index("date").sort_index()

    comparison = pd.DataFrame(index=active_result.equity_curve.index)
    comparison.index.name = "date"
    comparison["predicted_value"] = signal_frame["predicted_value"].reindex(comparison.index)
    comparison["threshold"] = threshold if threshold is not None else float("nan")
    comparison["active_equity_curve"] = active_result.equity_curve
    comparison["buy_and_hold_equity_curve"] = buy_hold_result.equity_curve.reindex(comparison.index)
    comparison["all_cash_equity_curve"] = cash_result.equity_curve.reindex(comparison.index)
    comparison["active_portfolio_returns"] = active_result.portfolio_returns
    comparison["buy_and_hold_portfolio_returns"] = buy_hold_result.portfolio_returns.reindex(comparison.index)
    comparison["all_cash_portfolio_returns"] = cash_result.portfolio_returns.reindex(comparison.index)
    comparison[f"{asset}_weight"] = active_result.weights[asset].reindex(comparison.index)
    cash_columns = [column for column in active_result.weights.columns if column != asset]
    if cash_columns:
        comparison["cash_weight"] = active_result.weights[cash_columns[0]].reindex(comparison.index)
    else:
        comparison["cash_weight"] = 0.0
    comparison["position_state"] = comparison[f"{asset}_weight"].fillna(0.0).gt(0.5).map({True: "risk_on", False: "risk_off"})
    comparison["next_day_active_return"] = comparison["active_portfolio_returns"].shift(-1)
    return comparison


def run_experiment(config_path: Path) -> ExperimentResult:
    config = load_experiment_config(config_path)
    adapter = get_region_adapter(config.data.region)
    bundle = adapter.load_bundle_for_experiment(config.data, config.model, config.split)

    if config.model.source == "external":
        forecasts = _build_external_forecasts(bundle, config)
    else:
        splits = _split_index(
            bundle.features.index,
            train_fraction=config.split.train_fraction,
            validation_fraction=config.split.validation_fraction,
            test_fraction=config.split.test_fraction,
        )
        features = bundle.features.loc[splits["train"].union(splits["validation"]).union(splits["test"]).union(splits["backtest"])]
        target = bundle.targets[config.model.target_column].loc[features.index]
        forecasts = generate_walk_forward_forecasts(
            features=features,
            target=target,
            model_factory=lambda: build_forecast_model(config.model.name, config.model.params),
            region=config.data.region,
            horizon=config.model.horizon,
            signal_name=config.model.signal_name,
            min_train_size=max(config.split.min_train_size, len(splits["train"])),
        )

    backtest_prices, backtest_forecasts = _select_backtest_window(bundle, forecasts, config)

    if config.model.target_column in bundle.targets.columns:
        actuals = bundle.targets[config.model.target_column].loc[backtest_forecasts["timestamp"]]
        forecast_metrics = compute_forecast_metrics(backtest_forecasts, actuals)
    else:
        forecast_metrics = {"available": 0.0}

    market_assets = [column for column in backtest_prices.columns if column != config.data.cash_asset_name]
    market_results: dict[str, dict[str, dict[str, float]]] = {}
    market_backtests: dict[str, BacktestResult] = {}
    benchmark_backtests: dict[str, dict[str, BacktestResult]] = {}

    for asset in market_assets:
        asset_prices = backtest_prices[[asset, config.data.cash_asset_name]].copy()
        strategy_params = dict(config.strategy.params)
        if config.strategy.name == "risk_on_off":
            strategy_params.setdefault("risk_asset", asset)
            strategy_params.setdefault("cash_asset", config.data.cash_asset_name)

        active_result = _run_strategy_for_prices(asset_prices, backtest_forecasts, config, config.strategy.name, strategy_params)
        buy_hold_result = _run_strategy_for_prices(
            asset_prices,
            backtest_forecasts,
            config,
            "buy_and_hold",
            {"target_weights": {asset: 1.0, config.data.cash_asset_name: 0.0}},
        )
        cash_result = _run_strategy_for_prices(
            asset_prices,
            backtest_forecasts,
            config,
            "buy_and_hold",
            {"target_weights": {asset: 0.0, config.data.cash_asset_name: 1.0}},
        )

        market_results[asset] = {
            "active_strategy": compute_portfolio_metrics(active_result.portfolio_returns, active_result.equity_curve),
            "buy_and_hold": compute_portfolio_metrics(buy_hold_result.portfolio_returns, buy_hold_result.equity_curve),
            "all_cash": compute_portfolio_metrics(cash_result.portfolio_returns, cash_result.equity_curve),
        }
        market_backtests[asset] = active_result
        benchmark_backtests[asset] = {
            "buy_and_hold": buy_hold_result,
            "all_cash": cash_result,
        }

    primary_asset = market_assets[0]
    backtest_result = market_backtests[primary_asset]
    portfolio_metrics = market_results[primary_asset]["active_strategy"]

    run_directory = _make_run_directory(config)
    (run_directory / "config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    (run_directory / "metadata.json").write_text(json.dumps(bundle.metadata, indent=2), encoding="utf-8")
    (run_directory / "forecast_metrics.json").write_text(json.dumps(forecast_metrics, indent=2), encoding="utf-8")
    (run_directory / "portfolio_metrics.json").write_text(json.dumps(portfolio_metrics, indent=2), encoding="utf-8")
    (run_directory / "market_results.json").write_text(json.dumps(market_results, indent=2), encoding="utf-8")
    viz_metadata = {
        "market_assets": market_assets,
        "primary_asset": primary_asset,
        "strategy_name": config.strategy.name,
        "strategy_params": config.strategy.params,
        "signal_name": config.model.signal_name,
        "target_column": config.model.target_column,
    }
    (run_directory / "viz_metadata.json").write_text(json.dumps(viz_metadata, indent=2), encoding="utf-8")

    if config.run.save_forecasts:
        backtest_forecasts.to_csv(run_directory / "forecasts.csv", index=False)
    if config.run.save_weights:
        for asset, result in market_backtests.items():
            _write_frame_csv(result.weights, run_directory / f"weights_{asset}.csv")

    _write_timeseries_csv(backtest_result.equity_curve, run_directory / "equity_curve.csv", "equity_curve")
    _write_timeseries_csv(backtest_result.portfolio_returns, run_directory / "portfolio_returns.csv", "portfolio_returns")
    for asset, result in market_backtests.items():
        _write_timeseries_csv(result.equity_curve, run_directory / f"equity_curve_{asset}.csv", "equity_curve")
        _write_timeseries_csv(result.portfolio_returns, run_directory / f"portfolio_returns_{asset}.csv", "portfolio_returns")
        _write_timeseries_csv(
            benchmark_backtests[asset]["buy_and_hold"].equity_curve,
            run_directory / f"equity_curve_{asset}_buy_and_hold.csv",
            "equity_curve",
        )
        _write_timeseries_csv(
            benchmark_backtests[asset]["all_cash"].equity_curve,
            run_directory / f"equity_curve_{asset}_all_cash.csv",
            "equity_curve",
        )
        _write_timeseries_csv(
            benchmark_backtests[asset]["buy_and_hold"].portfolio_returns,
            run_directory / f"portfolio_returns_{asset}_buy_and_hold.csv",
            "portfolio_returns",
        )
        _write_timeseries_csv(
            benchmark_backtests[asset]["all_cash"].portfolio_returns,
            run_directory / f"portfolio_returns_{asset}_all_cash.csv",
            "portfolio_returns",
        )
        comparison_frame = _build_comparison_frame(
            asset,
            result,
            benchmark_backtests[asset]["buy_and_hold"],
            benchmark_backtests[asset]["all_cash"],
            backtest_forecasts,
            config.strategy.params.get("upper_threshold"),
        )
        _write_frame_csv(comparison_frame, run_directory / f"viz_bundle_{asset}.csv")

    return ExperimentResult(
        config=config,
        forecasts=backtest_forecasts,
        backtest_result=backtest_result,
        forecast_metrics=forecast_metrics,
        portfolio_metrics=portfolio_metrics,
        run_directory=run_directory,
        market_results=market_results,
    )
