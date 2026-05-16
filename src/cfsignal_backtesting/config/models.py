"""Configuration models for reproducible experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class DataConfig:
    region: str = "europe"
    loader: str = "demo"
    frequency: str = "D"
    start_date: str = "2020-01-01"
    end_date: str = "2023-12-31"
    assets: list[str] = field(default_factory=lambda: ["renewables_proxy", "fossil_proxy", "cash_proxy"])
    forecast_path: str | None = None
    history_path: str | None = None
    market_paths: dict[str, str] = field(default_factory=dict)
    forecast_date_column: str = "date"
    forecast_country_column: str = "country"
    forecast_prediction_column: str = "predicted_cfr"
    forecast_actual_column: str = "actual_cfr"
    history_date_column: str = "date"
    history_country_column: str = "country"
    history_actual_column: str = "actual_cfr"
    price_date_column: str = "Date"
    price_value_column: str = "Adj Close"
    cash_asset_name: str = "cash_proxy"
    default_confidence: float = 1.0
    aggregation_method: str = "historical_mean_actual_cfr"
    weight_reference_end_date: str | None = None
    market_asset_order: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ModelConfig:
    name: str = "rolling_mean"
    source: str = "internal"
    horizon: int = 1
    target_column: str = "wind_capacity_factor"
    signal_name: str = "wind_capacity_factor_forecast"
    params: dict[str, Any] = field(default_factory=lambda: {"window": 7})


@dataclass(slots=True)
class StrategyConfig:
    name: str = "signal_threshold"
    rebalance_frequency: str = "W-FRI"
    params: dict[str, Any] = field(
        default_factory=lambda: {
            "renewable_asset": "renewables_proxy",
            "fossil_asset": "fossil_proxy",
            "cash_asset": "cash_proxy",
            "upper_threshold": 0.58,
            "lower_threshold": 0.42,
            "renewable_weight": 0.75,
            "fossil_weight": 0.15,
            "neutral_weight": 0.50,
        }
    )


@dataclass(slots=True)
class BacktestConfig:
    transaction_cost_bps: float = 5.0
    slippage_bps: float = 2.0
    rebalance_lag: int = 1
    initial_capital: float = 1_000_000.0
    allow_short: bool = False


@dataclass(slots=True)
class SplitConfig:
    train_fraction: float = 0.50
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    backtest_fraction: float = 0.20
    min_train_size: int = 90
    backtest_start_date: str | None = None
    backtest_end_date: str | None = None


@dataclass(slots=True)
class RunConfig:
    run_name: str = "europe_demo"
    output_root: str = "runs"
    save_forecasts: bool = True
    save_weights: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
