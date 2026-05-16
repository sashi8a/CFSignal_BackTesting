"""Baseline strategy implementations."""

from __future__ import annotations

import pandas as pd

from cfsignal_backtesting.strategy.base import AllocationStrategy


class BuyAndHoldStrategy(AllocationStrategy):
    def __init__(self, target_weights: dict[str, float]) -> None:
        self.target_weights = target_weights

    def generate_weights(self, forecasts: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
        weights = pd.DataFrame(index=prices.index, columns=prices.columns, data=0.0)
        for asset, weight in self.target_weights.items():
            if asset not in weights.columns:
                raise ValueError(f"Unknown asset in target_weights: {asset}")
            weights[asset] = weight
        return normalize_weights(weights)


class EqualWeightStrategy(AllocationStrategy):
    def generate_weights(self, forecasts: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
        weights = pd.DataFrame(1.0 / len(prices.columns), index=prices.index, columns=prices.columns)
        return normalize_weights(weights)


class ForecastUnawareAllocationStrategy(EqualWeightStrategy):
    """Alias baseline for clarity in reports."""


class SignalThresholdStrategy(AllocationStrategy):
    def __init__(
        self,
        renewable_asset: str,
        fossil_asset: str,
        cash_asset: str,
        upper_threshold: float,
        lower_threshold: float,
        renewable_weight: float,
        fossil_weight: float,
        neutral_weight: float,
    ) -> None:
        self.renewable_asset = renewable_asset
        self.fossil_asset = fossil_asset
        self.cash_asset = cash_asset
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold
        self.renewable_weight = renewable_weight
        self.fossil_weight = fossil_weight
        self.neutral_weight = neutral_weight

    def generate_weights(self, forecasts: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
        weights = pd.DataFrame(index=prices.index, columns=prices.columns, data=0.0)
        forecast_by_time = forecasts.set_index("timestamp").sort_index()

        for timestamp in weights.index:
            signal_value = float(forecast_by_time["predicted_value"].reindex([timestamp], method="ffill").iloc[0])
            if signal_value >= self.upper_threshold:
                weights.loc[timestamp, self.renewable_asset] = self.renewable_weight
                weights.loc[timestamp, self.fossil_asset] = self.fossil_weight
            elif signal_value <= self.lower_threshold:
                weights.loc[timestamp, self.renewable_asset] = self.fossil_weight
                weights.loc[timestamp, self.fossil_asset] = self.renewable_weight
            else:
                weights.loc[timestamp, self.renewable_asset] = self.neutral_weight
                weights.loc[timestamp, self.fossil_asset] = self.neutral_weight
            weights.loc[timestamp, self.cash_asset] = 1.0 - weights.loc[timestamp, [self.renewable_asset, self.fossil_asset]].sum()

        return normalize_weights(weights)


class ConfidenceScaledStrategy(AllocationStrategy):
    def __init__(
        self,
        renewable_asset: str,
        fossil_asset: str,
        cash_asset: str,
        center: float = 0.50,
        sensitivity: float = 1.5,
        max_risk_weight: float = 0.90,
    ) -> None:
        self.renewable_asset = renewable_asset
        self.fossil_asset = fossil_asset
        self.cash_asset = cash_asset
        self.center = center
        self.sensitivity = sensitivity
        self.max_risk_weight = max_risk_weight

    def generate_weights(self, forecasts: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
        weights = pd.DataFrame(index=prices.index, columns=prices.columns, data=0.0)
        forecast_by_time = forecasts.set_index("timestamp").sort_index()

        for timestamp in weights.index:
            row = forecast_by_time.reindex([timestamp], method="ffill").iloc[0]
            directional_signal = (float(row["predicted_value"]) - self.center) * self.sensitivity
            conviction = min(max(float(row["confidence"]), 0.0), 1.0)
            risk_budget = min(self.max_risk_weight, 0.35 + 0.55 * conviction)
            renewable_weight = min(max(0.0, 0.5 + directional_signal), risk_budget)
            fossil_weight = min(max(0.0, risk_budget - renewable_weight), risk_budget)
            weights.loc[timestamp, self.renewable_asset] = renewable_weight
            weights.loc[timestamp, self.fossil_asset] = fossil_weight
            weights.loc[timestamp, self.cash_asset] = 1.0 - renewable_weight - fossil_weight

        return normalize_weights(weights)


class MomentumBenchmarkStrategy(AllocationStrategy):
    def __init__(self, lookback: int = 20, cash_asset: str = "cash_proxy") -> None:
        self.lookback = lookback
        self.cash_asset = cash_asset

    def generate_weights(self, forecasts: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
        returns = prices.pct_change().fillna(0.0)
        trailing = (1.0 + returns).rolling(self.lookback).apply(lambda values: values.prod() - 1.0, raw=False)
        tradable_assets = [column for column in prices.columns if column != self.cash_asset]

        weights = pd.DataFrame(index=prices.index, columns=prices.columns, data=0.0)
        for timestamp in prices.index:
            momentums = trailing.loc[timestamp, tradable_assets].fillna(0.0)
            winner = momentums.idxmax()
            if momentums.max() <= 0.0:
                weights.loc[timestamp, self.cash_asset] = 1.0
            else:
                weights.loc[timestamp, winner] = 1.0
        return normalize_weights(weights)


class RiskOnOffStrategy(AllocationStrategy):
    def __init__(self, risk_asset: str, cash_asset: str, upper_threshold: float) -> None:
        self.risk_asset = risk_asset
        self.cash_asset = cash_asset
        self.upper_threshold = upper_threshold

    def generate_weights(self, forecasts: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
        weights = pd.DataFrame(index=prices.index, columns=prices.columns, data=0.0)
        forecast_by_time = forecasts.set_index("timestamp").sort_index()

        for timestamp in weights.index:
            signal_value = float(forecast_by_time["predicted_value"].reindex([timestamp], method="ffill").iloc[0])
            if signal_value >= self.upper_threshold:
                weights.loc[timestamp, self.risk_asset] = 1.0
            else:
                weights.loc[timestamp, self.cash_asset] = 1.0
        return normalize_weights(weights)


def normalize_weights(weights: pd.DataFrame) -> pd.DataFrame:
    clipped = weights.fillna(0.0).clip(lower=0.0)
    row_sums = clipped.sum(axis=1)
    row_sums = row_sums.replace(0.0, 1.0)
    return clipped.div(row_sums, axis=0)
