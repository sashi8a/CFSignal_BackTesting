"""Strategy registry."""

from __future__ import annotations

from cfsignal_backtesting.strategy.base import AllocationStrategy
from cfsignal_backtesting.strategy.baselines import (
    BuyAndHoldStrategy,
    ConfidenceScaledStrategy,
    EqualWeightStrategy,
    ForecastUnawareAllocationStrategy,
    MomentumBenchmarkStrategy,
    RiskOnOffStrategy,
    SignalThresholdStrategy,
)


STRATEGIES: dict[str, type[AllocationStrategy]] = {
    "buy_and_hold": BuyAndHoldStrategy,
    "equal_weight": EqualWeightStrategy,
    "forecast_unaware": ForecastUnawareAllocationStrategy,
    "signal_threshold": SignalThresholdStrategy,
    "confidence_scaled": ConfidenceScaledStrategy,
    "momentum_benchmark": MomentumBenchmarkStrategy,
    "risk_on_off": RiskOnOffStrategy,
}


def build_strategy(name: str, params: dict) -> AllocationStrategy:
    try:
        strategy_class = STRATEGIES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown strategy: {name}") from exc
    return strategy_class(**params)
