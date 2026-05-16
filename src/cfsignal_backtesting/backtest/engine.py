"""Portfolio backtesting engine."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(slots=True)
class BacktestResult:
    weights: pd.DataFrame
    shifted_weights: pd.DataFrame
    asset_returns: pd.DataFrame
    portfolio_returns: pd.Series
    equity_curve: pd.Series
    turnover: pd.Series
    transaction_costs: pd.Series


def run_backtest(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    transaction_cost_bps: float,
    slippage_bps: float,
    rebalance_lag: int,
    initial_capital: float,
) -> BacktestResult:
    if not prices.index.equals(weights.index):
        raise ValueError("Prices and weights must share the same index.")

    clean_prices = prices.ffill().dropna(how="any")
    clean_weights = weights.reindex(clean_prices.index).ffill().fillna(0.0)

    asset_returns = clean_prices.pct_change().fillna(0.0)
    shifted_weights = clean_weights.shift(rebalance_lag).fillna(0.0)
    shifted_weights = shifted_weights.div(shifted_weights.sum(axis=1).replace(0.0, 1.0), axis=0)

    turnover = clean_weights.diff().abs().sum(axis=1).fillna(clean_weights.abs().sum(axis=1))
    total_cost_rate = (transaction_cost_bps + slippage_bps) / 10_000.0
    transaction_costs = turnover * total_cost_rate

    gross_returns = (shifted_weights * asset_returns).sum(axis=1)
    portfolio_returns = gross_returns - transaction_costs
    equity_curve = initial_capital * (1.0 + portfolio_returns).cumprod()

    return BacktestResult(
        weights=clean_weights,
        shifted_weights=shifted_weights,
        asset_returns=asset_returns,
        portfolio_returns=portfolio_returns,
        equity_curve=equity_curve,
        turnover=turnover,
        transaction_costs=transaction_costs,
    )
