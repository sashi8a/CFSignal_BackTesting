"""Notebook-friendly workflow for running a minimal backtest in Colab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cfsignal_backtesting.backtest.engine import BacktestResult, run_backtest
from cfsignal_backtesting.evaluation.metrics import compute_forecast_metrics, compute_portfolio_metrics
from cfsignal_backtesting.strategy.registry import build_strategy


@dataclass(slots=True)
class AssetNotebookResult:
    asset: str
    forecasts: pd.DataFrame
    prices: pd.DataFrame
    comparison: pd.DataFrame
    backtest_result: BacktestResult
    forecast_metrics: dict[str, float]
    portfolio_metrics: dict[str, float]


@dataclass(slots=True)
class NotebookExperimentResult:
    aggregated_signal: pd.DataFrame
    country_weights: pd.Series
    assets: dict[str, AssetNotebookResult]
    metadata: dict[str, Any]


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file format for {path}. Expected .csv or .parquet")


def _prepare_country_frames(
    forecast_path: str | Path,
    history_path: str | Path,
    forecast_date_column: str = "date",
    forecast_country_column: str = "country",
    forecast_prediction_column: str = "predicted_cfr",
    forecast_actual_column: str = "actual_cfr",
    history_date_column: str = "date",
    history_country_column: str = "country",
    history_actual_column: str = "actual_cfr",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    forecast_frame = _read_table(forecast_path).rename(
        columns={
            forecast_date_column: "date",
            forecast_country_column: "country",
            forecast_prediction_column: "predicted_cfr",
            forecast_actual_column: "actual_cfr",
        }
    )
    history_frame = _read_table(history_path).rename(
        columns={
            history_date_column: "date",
            history_country_column: "country",
            history_actual_column: "actual_cfr",
        }
    )

    required_forecast = {"date", "country", "predicted_cfr", "actual_cfr"}
    required_history = {"date", "country", "actual_cfr"}
    if not required_forecast.issubset(forecast_frame.columns):
        raise ValueError(f"Forecast file is missing required columns: {sorted(required_forecast - set(forecast_frame.columns))}")
    if not required_history.issubset(history_frame.columns):
        raise ValueError(f"History file is missing required columns: {sorted(required_history - set(history_frame.columns))}")

    forecast_frame["date"] = pd.to_datetime(forecast_frame["date"], format="mixed", errors="raise")
    history_frame["date"] = pd.to_datetime(history_frame["date"], format="mixed", errors="raise")
    forecast_frame = forecast_frame.drop_duplicates(subset=["date", "country"]).sort_values(["date", "country"])
    history_frame = history_frame.drop_duplicates(subset=["date", "country"]).sort_values(["date", "country"])
    return forecast_frame, history_frame


def aggregate_country_forecasts(
    forecast_path: str | Path,
    history_path: str | Path,
    backtest_start_date: str,
    backtest_end_date: str | None = None,
    weight_reference_end_date: str | None = None,
    confidence: float = 1.0,
) -> tuple[pd.DataFrame, pd.Series]:
    forecast_frame, history_frame = _prepare_country_frames(forecast_path, history_path)

    backtest_start = pd.Timestamp(backtest_start_date)
    backtest_end = pd.Timestamp(backtest_end_date) if backtest_end_date else pd.Timestamp.max
    reference_end = pd.Timestamp(weight_reference_end_date) if weight_reference_end_date else backtest_start - pd.Timedelta(days=1)

    weighting_history = history_frame.loc[history_frame["date"] <= reference_end].copy()
    if weighting_history.empty:
        raise ValueError("No historical rows available before the weighting reference end date.")
    country_weights = weighting_history.groupby("country")["actual_cfr"].mean()
    country_weights = country_weights[country_weights > 0]
    country_weights = country_weights / country_weights.sum()

    forecast_frame = forecast_frame.loc[(forecast_frame["date"] >= backtest_start) & (forecast_frame["date"] <= backtest_end)].copy()
    forecast_frame = forecast_frame.merge(country_weights.rename("weight"), left_on="country", right_index=True, how="inner")
    if forecast_frame.empty:
        raise ValueError("No forecast rows overlap the selected backtest window after applying weights.")

    aggregated = (
        forecast_frame.groupby("date")
        .apply(
            lambda group: pd.Series(
                {
                    "predicted_value": float((group["predicted_cfr"] * group["weight"]).sum()),
                    "actual_value": float((group["actual_cfr"] * group["weight"]).sum()),
                    "country_count": int(group["country"].nunique()),
                    "coverage": float(group["weight"].sum()),
                }
            )
        )
        .reset_index()
        .sort_values("date")
    )
    aggregated["confidence"] = confidence
    return aggregated, country_weights.sort_index()


def load_market_prices(
    price_path: str | Path,
    asset_name: str,
    date_column: str = "Date",
    price_column: str = "Adj Close",
) -> pd.DataFrame:
    price_frame = _read_table(price_path)
    if date_column not in price_frame.columns or price_column not in price_frame.columns:
        raise ValueError(f"Price file must contain {date_column!r} and {price_column!r}.")
    price_frame = price_frame[[date_column, price_column]].copy()
    price_frame[date_column] = pd.to_datetime(price_frame[date_column], format="mixed", errors="raise")
    price_frame = price_frame.rename(columns={date_column: "date", price_column: asset_name})
    price_frame = price_frame.drop_duplicates(subset="date").sort_values("date")
    return price_frame


def build_price_frame(
    price_path: str | Path,
    asset_name: str,
    start_date: str,
    end_date: str | None = None,
    cash_asset_name: str = "cash_proxy",
    annual_cash_rate: float = 0.02,
) -> pd.DataFrame:
    prices = load_market_prices(price_path, asset_name)
    prices = prices.loc[prices["date"] >= pd.Timestamp(start_date)].copy()
    if end_date:
        prices = prices.loc[prices["date"] <= pd.Timestamp(end_date)].copy()
    if prices.empty:
        raise ValueError(f"No price rows available for {asset_name} in the selected date range.")
    prices[cash_asset_name] = 100.0 * (1.0 + annual_cash_rate / 252.0) ** np.arange(1, len(prices) + 1)
    return prices


def run_notebook_strategy(
    signal_frame: pd.DataFrame,
    price_frame: pd.DataFrame,
    asset_name: str,
    upper_threshold: float,
    cash_asset_name: str = "cash_proxy",
    transaction_cost_bps: float = 5.0,
    slippage_bps: float = 2.0,
    rebalance_lag: int = 1,
    initial_capital: float = 1_000_000.0,
) -> AssetNotebookResult:
    signal = signal_frame.copy()
    signal["date"] = pd.to_datetime(signal["date"])
    prices = price_frame.copy()
    prices["date"] = pd.to_datetime(prices["date"])

    common_dates = signal["date"].isin(prices["date"])
    signal = signal.loc[common_dates].copy()
    prices = prices.loc[prices["date"].isin(signal["date"])].copy()
    prices = prices.sort_values("date").set_index("date")
    signal = signal.sort_values("date")

    forecasts = pd.DataFrame(
        {
            "timestamp": signal["date"],
            "region": "europe",
            "horizon": 1,
            "signal_name": "aggregated_cfr_signal",
            "predicted_value": signal["predicted_value"].astype(float).to_numpy(),
            "confidence": signal["confidence"].astype(float).to_numpy(),
        }
    )

    strategy = build_strategy(
        "risk_on_off",
        {"risk_asset": asset_name, "cash_asset": cash_asset_name, "upper_threshold": upper_threshold},
    )
    weights = strategy.generate_weights(forecasts, prices)
    backtest_result = run_backtest(
        prices=prices,
        weights=weights,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
        rebalance_lag=rebalance_lag,
        initial_capital=initial_capital,
    )

    actuals = signal.set_index("date")["actual_value"]
    forecast_metrics = compute_forecast_metrics(forecasts, actuals)
    portfolio_metrics = compute_portfolio_metrics(backtest_result.portfolio_returns, backtest_result.equity_curve)

    comparison = pd.DataFrame(index=backtest_result.equity_curve.index)
    comparison.index.name = "date"
    comparison["predicted_value"] = signal.set_index("date")["predicted_value"].reindex(comparison.index)
    comparison["actual_value"] = signal.set_index("date")["actual_value"].reindex(comparison.index)
    comparison["threshold"] = upper_threshold
    comparison["active_equity_curve"] = backtest_result.equity_curve
    comparison["active_portfolio_returns"] = backtest_result.portfolio_returns
    comparison[asset_name] = backtest_result.weights[asset_name]
    comparison[cash_asset_name] = backtest_result.weights[cash_asset_name]
    comparison["position_state"] = np.where(comparison[asset_name].fillna(0.0) > 0.5, asset_name, cash_asset_name)
    comparison["next_day_active_return"] = comparison["active_portfolio_returns"].shift(-1)
    comparison = comparison.reset_index()

    return AssetNotebookResult(
        asset=asset_name,
        forecasts=forecasts,
        prices=prices.reset_index(),
        comparison=comparison,
        backtest_result=backtest_result,
        forecast_metrics=forecast_metrics,
        portfolio_metrics=portfolio_metrics,
    )


def run_colab_experiment(
    forecast_path: str | Path,
    history_path: str | Path,
    market_paths: dict[str, str | Path],
    backtest_start_date: str = "2019-03-01",
    backtest_end_date: str | None = None,
    weight_reference_end_date: str | None = None,
    upper_threshold: float = 0.17,
    annual_cash_rate: float = 0.02,
) -> NotebookExperimentResult:
    aggregated_signal, country_weights = aggregate_country_forecasts(
        forecast_path=forecast_path,
        history_path=history_path,
        backtest_start_date=backtest_start_date,
        backtest_end_date=backtest_end_date,
        weight_reference_end_date=weight_reference_end_date,
    )

    assets: dict[str, AssetNotebookResult] = {}
    for asset_name, market_path in market_paths.items():
        price_frame = build_price_frame(
            price_path=market_path,
            asset_name=asset_name,
            start_date=backtest_start_date,
            end_date=backtest_end_date,
            annual_cash_rate=annual_cash_rate,
        )
        assets[asset_name] = run_notebook_strategy(
            signal_frame=aggregated_signal,
            price_frame=price_frame,
            asset_name=asset_name,
            upper_threshold=upper_threshold,
        )

    return NotebookExperimentResult(
        aggregated_signal=aggregated_signal,
        country_weights=country_weights,
        assets=assets,
        metadata={
            "backtest_start_date": backtest_start_date,
            "backtest_end_date": backtest_end_date,
            "weight_reference_end_date": weight_reference_end_date or str((pd.Timestamp(backtest_start_date) - pd.Timedelta(days=1)).date()),
            "upper_threshold": upper_threshold,
        },
    )


def plot_signal_and_action(result: AssetNotebookResult) -> go.Figure:
    frame = result.comparison.copy()
    action = np.where(frame["position_state"].eq(result.asset), 1.0, -1.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frame["date"], y=frame["predicted_value"], mode="lines", name="Predicted CFR", line={"color": "#0a7f5a"}))
    fig.add_trace(go.Scatter(x=frame["date"], y=frame["actual_value"], mode="lines", name="Actual CFR", line={"color": "#5b7c99"}))
    fig.add_hline(y=float(frame["threshold"].iloc[0]), line_dash="dash", line_color="#d95f02", annotation_text="Threshold")
    fig.add_trace(
        go.Scatter(
            x=frame["date"],
            y=action,
            mode="lines",
            name="Action",
            yaxis="y2",
            line={"color": "#6a3d9a", "shape": "hv"},
        )
    )
    fig.update_layout(
        title=f"{result.asset}: Signal and Action",
        xaxis_title="Date",
        yaxis={"title": "Aggregated CFR"},
        yaxis2={"title": "Action", "overlaying": "y", "side": "right", "tickvals": [-1, 1], "ticktext": ["Cash", result.asset], "range": [-1.2, 1.2]},
        hovermode="x unified",
    )
    return fig


def plot_performance(result: AssetNotebookResult, rolling_window: int = 21) -> go.Figure:
    frame = result.comparison.copy()
    action = np.where(frame["position_state"].eq(result.asset), 1.0, -1.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frame["date"], y=frame["active_equity_curve"], mode="lines", name="Active equity", line={"color": "#0a7f5a"}))
    fig.add_trace(go.Scatter(x=frame["date"], y=frame["active_portfolio_returns"].rolling(rolling_window).mean(), mode="lines", name=f"{rolling_window}D avg return", line={"color": "#1f77b4"}))
    fig.add_trace(go.Scatter(x=frame["date"], y=action, mode="lines", name="Action", yaxis="y2", line={"color": "#6a3d9a", "shape": "hv"}))
    fig.update_layout(
        title=f"{result.asset}: Performance and Action",
        xaxis_title="Date",
        yaxis={"title": "Equity / Rolling return"},
        yaxis2={"title": "Action", "overlaying": "y", "side": "right", "tickvals": [-1, 1], "ticktext": ["Cash", result.asset], "range": [-1.2, 1.2]},
        hovermode="x unified",
    )
    return fig
