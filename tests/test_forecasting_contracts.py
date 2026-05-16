from __future__ import annotations

from pathlib import Path

import pandas as pd

from cfsignal_backtesting.forecasting.baselines import PersistenceForecastModel, RollingMeanForecastModel
from cfsignal_backtesting.forecasting.walk_forward import generate_walk_forward_forecasts


def _sample_features() -> pd.DataFrame:
    index = pd.date_range("2022-01-01", periods=15, freq="D")
    return pd.DataFrame({"feature": range(15)}, index=index)


def _sample_target() -> pd.Series:
    index = pd.date_range("2022-01-01", periods=15, freq="D")
    return pd.Series([0.4 + 0.01 * value for value in range(15)], index=index, name="target")


def test_forecast_models_share_fit_predict_save_load_contract(tmp_path: Path) -> None:
    features = _sample_features()
    target = _sample_target()

    for model in (PersistenceForecastModel(), RollingMeanForecastModel(window=3)):
        model.fit(features, target)
        predictions = model.predict(features.tail(2))
        assert len(predictions) == 2

        path = tmp_path / f"{model.__class__.__name__}.json"
        model.save(path)
        restored = model.__class__.load(path)
        restored_predictions = restored.predict(features.tail(2))
        assert restored_predictions.equals(predictions)


def test_walk_forward_outputs_standard_schema() -> None:
    forecasts = generate_walk_forward_forecasts(
        features=_sample_features(),
        target=_sample_target(),
        model_factory=lambda: RollingMeanForecastModel(window=3),
        region="europe",
        horizon=1,
        signal_name="wind_capacity_factor_forecast",
        min_train_size=5,
    )
    assert list(forecasts.columns) == [
        "timestamp",
        "region",
        "horizon",
        "signal_name",
        "predicted_value",
        "confidence",
    ]
