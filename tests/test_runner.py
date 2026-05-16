from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cfsignal_backtesting.experiments.runner import run_experiment


def test_demo_experiment_is_reproducible(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "data:",
                "  region: europe",
                "  loader: demo",
                "  start_date: '2020-01-01'",
                "  end_date: '2020-12-31'",
                "model:",
                "  name: rolling_mean",
                "  target_column: wind_capacity_factor",
                "  signal_name: wind_capacity_factor_forecast",
                "  params:",
                "    window: 7",
                "strategy:",
                "  name: signal_threshold",
                "  rebalance_frequency: W-FRI",
                "  params:",
                "    renewable_asset: renewables_proxy",
                "    fossil_asset: fossil_proxy",
                "    cash_asset: cash_proxy",
                "    upper_threshold: 0.57",
                "    lower_threshold: 0.43",
                "    renewable_weight: 0.75",
                "    fossil_weight: 0.15",
                "    neutral_weight: 0.50",
                "backtest:",
                "  transaction_cost_bps: 5.0",
                "  slippage_bps: 2.0",
                "  rebalance_lag: 1",
                "  initial_capital: 1000000.0",
                "split:",
                "  train_fraction: 0.50",
                "  validation_fraction: 0.15",
                "  test_fraction: 0.15",
                "  min_train_size: 30",
                "run:",
                "  run_name: regression_demo",
                f"  output_root: '{tmp_path.as_posix()}'",
            ]
        ),
        encoding="utf-8",
    )

    first = run_experiment(config_path)
    second = run_experiment(config_path)

    first_metrics = json.loads((first.run_directory / "portfolio_metrics.json").read_text(encoding="utf-8"))
    second_metrics = json.loads((second.run_directory / "portfolio_metrics.json").read_text(encoding="utf-8"))
    assert first_metrics == second_metrics


def test_real_data_experiment_runs_parallel_market_backtests(tmp_path: Path) -> None:
    forecast_path = tmp_path / "forecast.csv"
    history_path = tmp_path / "history.csv"
    inrg_path = tmp_path / "INRG.csv"
    exh1_path = tmp_path / "EXH1.csv"
    config_path = tmp_path / "real_config.yaml"

    forecast = pd.DataFrame(
        {
            "date": ["2019-03-01", "2019-03-01", "2019-03-04", "2019-03-04"],
            "country": ["AL", "AT", "AL", "AT"],
            "predicted_cfr": [0.20, 0.30, 0.10, 0.40],
            "actual_cfr": [0.18, 0.28, 0.12, 0.35],
        }
    )
    history = pd.DataFrame(
        {
            "date": ["2019-02-27", "2019-02-27", "2019-02-28", "2019-02-28"],
            "country": ["AL", "AT", "AL", "AT"],
            "actual_cfr": [0.20, 0.40, 0.30, 0.50],
        }
    )
    inrg = pd.DataFrame({"Date": ["2019-03-01", "2019-03-04"], "Adj Close": [100.0, 101.0]})
    exh1 = pd.DataFrame({"Date": ["2019-03-01", "2019-03-04"], "Adj Close": [50.0, 49.0]})

    forecast.to_csv(forecast_path, index=False)
    history.to_csv(history_path, index=False)
    inrg.to_csv(inrg_path, index=False)
    exh1.to_csv(exh1_path, index=False)

    config_path.write_text(
        "\n".join(
            [
                "data:",
                "  region: europe",
                "  loader: real_local",
                f"  forecast_path: '{forecast_path.as_posix()}'",
                f"  history_path: '{history_path.as_posix()}'",
                "  market_paths:",
                f"    INRG: '{inrg_path.as_posix()}'",
                f"    EXH1: '{exh1_path.as_posix()}'",
                "  market_asset_order:",
                "    - INRG",
                "    - EXH1",
                "model:",
                "  source: external",
                "  name: external_country_forecast",
                "  target_column: europe_actual_cfr",
                "  signal_name: europe_weighted_solar_cfr_forecast",
                "strategy:",
                "  name: risk_on_off",
                "  rebalance_frequency: D",
                "  params:",
                "    upper_threshold: 0.24",
                "backtest:",
                "  transaction_cost_bps: 0.0",
                "  slippage_bps: 0.0",
                "  rebalance_lag: 1",
                "  initial_capital: 1000.0",
                "split:",
                "  backtest_start_date: '2019-03-01'",
                "  backtest_end_date: '2019-03-04'",
                "run:",
                "  run_name: real_data_demo",
                f"  output_root: '{tmp_path.as_posix()}'",
            ]
        ),
        encoding="utf-8",
    )

    result = run_experiment(config_path)
    assert set(result.market_results) == {"INRG", "EXH1"}
    assert "active_strategy" in result.market_results["INRG"]
    assert result.forecast_metrics["rmse"] >= 0.0
    assert (result.run_directory / "market_results.json").exists()
    weights_frame = pd.read_csv(result.run_directory / "weights_INRG.csv")
    assert "date" in weights_frame.columns
    comparison_frame = pd.read_csv(result.run_directory / "viz_bundle_INRG.csv")
    assert {"date", "predicted_value", "active_equity_curve", "buy_and_hold_equity_curve", "all_cash_equity_curve"}.issubset(
        comparison_frame.columns
    )
