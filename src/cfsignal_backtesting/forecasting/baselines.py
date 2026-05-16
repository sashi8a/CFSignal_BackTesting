"""Baseline forecasting models for early experimentation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cfsignal_backtesting.forecasting.base import ForecastModel


class PersistenceForecastModel(ForecastModel):
    def __init__(self, fallback_value: float = 0.5) -> None:
        self.fallback_value = fallback_value
        self.last_value = fallback_value

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "PersistenceForecastModel":
        if target.empty:
            raise ValueError("Target cannot be empty.")
        self.last_value = float(target.iloc[-1])
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        return pd.Series(self.last_value, index=features.index, name="prediction")

    def save(self, path: Path) -> None:
        payload = {"fallback_value": self.fallback_value, "last_value": self.last_value}
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PersistenceForecastModel":
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = cls(fallback_value=payload["fallback_value"])
        model.last_value = payload["last_value"]
        return model


class RollingMeanForecastModel(ForecastModel):
    def __init__(self, window: int = 7, fallback_value: float = 0.5) -> None:
        if window <= 0:
            raise ValueError("Window must be positive.")
        self.window = window
        self.fallback_value = fallback_value
        self.training_target = pd.Series(dtype="float64")

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "RollingMeanForecastModel":
        if target.empty:
            raise ValueError("Target cannot be empty.")
        self.training_target = target.astype(float).copy()
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        if self.training_target.empty:
            raise ValueError("Model must be fit before prediction.")
        mean_value = float(self.training_target.tail(self.window).mean())
        if pd.isna(mean_value):
            mean_value = self.fallback_value
        return pd.Series(mean_value, index=features.index, name="prediction")

    def save(self, path: Path) -> None:
        payload = {
            "window": self.window,
            "fallback_value": self.fallback_value,
            "training_target": [
                {"timestamp": str(index), "value": float(value)}
                for index, value in self.training_target.items()
            ],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RollingMeanForecastModel":
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = cls(window=payload["window"], fallback_value=payload["fallback_value"])
        model.training_target = pd.Series(
            data=[item["value"] for item in payload["training_target"]],
            index=pd.to_datetime([item["timestamp"] for item in payload["training_target"]]),
            dtype="float64",
        )
        return model
