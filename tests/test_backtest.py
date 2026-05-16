from __future__ import annotations

import numpy as np
import pandas as pd

from cfsignal_backtesting.backtest.engine import run_backtest
from cfsignal_backtesting.strategy.baselines import EqualWeightStrategy, SignalThresholdStrategy


def _sample_prices() -> pd.DataFrame:
    index = pd.date_range("2022-01-01", periods=6, freq="D")
    return pd.DataFrame(
        {
            "renewables_proxy": [100, 102, 101, 103, 104, 106],
            "fossil_proxy": [100, 99, 100, 101, 100, 99],
            "cash_proxy": [100, 100.01, 100.02, 100.03, 100.04, 100.05],
        },
        index=index,
    )


def test_backtest_applies_rebalance_lag_without_lookahead() -> None:
    prices = _sample_prices()
    weights = pd.DataFrame(
        {
            "renewables_proxy": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            "fossil_proxy": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            "cash_proxy": [0.0] * 6,
        },
        index=prices.index,
    )

    result = run_backtest(prices, weights, transaction_cost_bps=0.0, slippage_bps=0.0, rebalance_lag=1, initial_capital=100.0)

    assert np.isclose(result.shifted_weights.iloc[0].sum(), 0.0)
    assert result.shifted_weights.iloc[1]["renewables_proxy"] == 1.0
    assert result.shifted_weights.iloc[2]["fossil_proxy"] == 1.0


def test_equal_weight_strategy_normalizes_portfolio() -> None:
    prices = _sample_prices()
    weights = EqualWeightStrategy().generate_weights(forecasts=pd.DataFrame(), prices=prices)
    assert np.allclose(weights.sum(axis=1).to_numpy(), 1.0)


def test_signal_threshold_strategy_generates_valid_weights() -> None:
    prices = _sample_prices()
    forecasts = pd.DataFrame(
        {
            "timestamp": prices.index,
            "region": ["europe"] * len(prices),
            "horizon": [1] * len(prices),
            "signal_name": ["wind_capacity_factor_forecast"] * len(prices),
            "predicted_value": [0.7, 0.65, 0.5, 0.35, 0.6, 0.4],
            "confidence": [0.8] * len(prices),
        }
    )

    strategy = SignalThresholdStrategy(
        renewable_asset="renewables_proxy",
        fossil_asset="fossil_proxy",
        cash_asset="cash_proxy",
        upper_threshold=0.55,
        lower_threshold=0.45,
        renewable_weight=0.75,
        fossil_weight=0.15,
        neutral_weight=0.50,
    )
    weights = strategy.generate_weights(forecasts=forecasts, prices=prices)
    assert np.allclose(weights.sum(axis=1).to_numpy(), 1.0)
    assert (weights >= 0.0).all().all()
