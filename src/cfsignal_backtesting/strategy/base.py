"""Strategy interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class AllocationStrategy(ABC):
    @abstractmethod
    def generate_weights(self, forecasts: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
        """Return portfolio weights indexed by timestamp."""
