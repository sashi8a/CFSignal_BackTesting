"""Forecast model interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class ForecastModel(ABC):
    """Shared interface for all forecasting models."""

    @abstractmethod
    def fit(self, features: pd.DataFrame, target: pd.Series) -> "ForecastModel":
        """Fit the model on historical data."""

    @abstractmethod
    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Generate predictions indexed by forecast timestamp."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the fitted model."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "ForecastModel":
        """Load a persisted model."""
