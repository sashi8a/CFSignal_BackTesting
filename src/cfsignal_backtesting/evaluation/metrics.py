"""Forecast and portfolio evaluation metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def compute_forecast_metrics(forecasts: pd.DataFrame, actuals: pd.Series) -> dict[str, float]:
    aligned_actuals = actuals.reindex(pd.to_datetime(forecasts["timestamp"]))
    predicted = forecasts["predicted_value"].astype(float).to_numpy()
    actual = aligned_actuals.astype(float).to_numpy()

    errors = predicted - actual
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    directional_accuracy = float(np.mean((predicted >= np.nanmean(actual)) == (actual >= np.nanmean(actual))))

    return {
        "mae": mae,
        "rmse": rmse,
        "directional_accuracy": directional_accuracy,
    }


def compute_portfolio_metrics(portfolio_returns: pd.Series, equity_curve: pd.Series, trading_days: int = 252) -> dict[str, float]:
    clean_returns = portfolio_returns.fillna(0.0)
    total_return = float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1.0) if len(equity_curve) > 1 else 0.0
    annualized_return = float((1.0 + clean_returns.mean()) ** trading_days - 1.0)
    annualized_volatility = float(clean_returns.std(ddof=0) * math.sqrt(trading_days))
    sharpe_ratio = annualized_return / annualized_volatility if annualized_volatility > 0 else 0.0

    running_peak = equity_curve.cummax()
    drawdown = equity_curve / running_peak - 1.0
    max_drawdown = float(drawdown.min())

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": float(sharpe_ratio),
        "max_drawdown": max_drawdown,
    }
