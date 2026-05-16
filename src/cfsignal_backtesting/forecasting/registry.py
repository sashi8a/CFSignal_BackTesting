"""Forecast model registry."""

from __future__ import annotations

from cfsignal_backtesting.forecasting.base import ForecastModel
from cfsignal_backtesting.forecasting.baselines import PersistenceForecastModel, RollingMeanForecastModel


FORECAST_MODELS: dict[str, type[ForecastModel]] = {
    "persistence": PersistenceForecastModel,
    "rolling_mean": RollingMeanForecastModel,
}


def build_forecast_model(name: str, params: dict) -> ForecastModel:
    try:
        model_class = FORECAST_MODELS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown forecast model: {name}") from exc
    return model_class(**params)
