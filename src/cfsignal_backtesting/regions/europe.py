"""Europe region adapter."""

from __future__ import annotations

from cfsignal_backtesting.config.models import DataConfig
from cfsignal_backtesting.data.contracts import DatasetBundle
from cfsignal_backtesting.data.demo import DemoDataSpec, generate_demo_europe_dataset
from cfsignal_backtesting.data.real_local import build_real_local_bundle
from cfsignal_backtesting.regions.base import RegionAdapter


class EuropeRegionAdapter(RegionAdapter):
    region_name = "europe"

    def load_bundle(self, config: DataConfig) -> DatasetBundle:
        raise NotImplementedError("Use load_bundle_for_experiment with model and split configs.")

    def load_bundle_for_experiment(self, data_config: DataConfig, model_config, split_config) -> DatasetBundle:
        if data_config.loader == "demo":
            spec = DemoDataSpec(
                start_date=data_config.start_date,
                end_date=data_config.end_date,
                frequency=data_config.frequency,
            )
            return generate_demo_europe_dataset(spec)
        if data_config.loader == "real_local":
            return build_real_local_bundle(data_config, model_config, split_config)
        raise ValueError(f"Unsupported Europe loader: {data_config.loader}")
