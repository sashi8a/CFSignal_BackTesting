"""Walk-forward forecasting utilities."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from cfsignal_backtesting.data.contracts import FORECAST_COLUMNS
from cfsignal_backtesting.forecasting.base import ForecastModel


def generate_walk_forward_forecasts(
    features: pd.DataFrame,
    target: pd.Series,
    model_factory: Callable[[], ForecastModel],
    region: str,
    horizon: int,
    signal_name: str,
    min_train_size: int,
) -> pd.DataFrame:
    if len(features) != len(target):
        raise ValueError("Features and target must have equal length.")
    if min_train_size <= 0:
        raise ValueError("min_train_size must be positive.")
    if len(features) <= min_train_size:
        raise ValueError("Dataset is too short for walk-forward forecasting.")

    rows: list[dict[str, object]] = []
    for loc in range(min_train_size, len(features) - horizon + 1):
        cutoff = features.index[loc]
        history_features = features.iloc[:loc]
        history_target = target.iloc[:loc]
        predict_features = features.iloc[loc : loc + 1]

        model = model_factory()
        model.fit(history_features, history_target)
        prediction = float(model.predict(predict_features).iloc[0])
        confidence = max(0.0, 1.0 - abs(prediction - float(history_target.mean())))

        rows.append(
            {
                "timestamp": cutoff,
                "region": region,
                "horizon": horizon,
                "signal_name": signal_name,
                "predicted_value": prediction,
                "confidence": min(confidence, 1.0),
            }
        )

    frame = pd.DataFrame(rows, columns=FORECAST_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame
