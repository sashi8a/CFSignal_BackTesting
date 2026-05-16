"""Region adapter contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod

from cfsignal_backtesting.config.models import DataConfig, ModelConfig, SplitConfig
from cfsignal_backtesting.data.contracts import DatasetBundle


class RegionAdapter(ABC):
    region_name: str

    @abstractmethod
    def load_bundle_for_experiment(self, data_config: DataConfig, model_config: ModelConfig, split_config: SplitConfig) -> DatasetBundle:
        """Load a standardized dataset bundle for a region."""
