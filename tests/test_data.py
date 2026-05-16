from __future__ import annotations

import pandas as pd
import pytest

from cfsignal_backtesting.data.contracts import DatasetBundle, align_bundle
from cfsignal_backtesting.data.demo import DemoDataSpec, generate_demo_europe_dataset
from cfsignal_backtesting.regions.registry import get_region_adapter


def test_demo_dataset_aligns_indexes() -> None:
    bundle = generate_demo_europe_dataset(DemoDataSpec(start_date="2021-01-01", end_date="2021-03-31"))
    assert bundle.features.index.equals(bundle.targets.index)
    assert bundle.targets.index.equals(bundle.prices.index)


def test_align_bundle_rejects_non_overlapping_indexes() -> None:
    features = pd.DataFrame({"x": [1.0]}, index=pd.to_datetime(["2021-01-01"]))
    targets = pd.DataFrame({"y": [2.0]}, index=pd.to_datetime(["2021-01-02"]))
    prices = pd.DataFrame({"z": [3.0]}, index=pd.to_datetime(["2021-01-03"]))

    with pytest.raises(ValueError, match="No overlapping timestamps"):
        align_bundle(DatasetBundle(features=features, targets=targets, prices=prices, metadata={}))


def test_region_adapter_registry_returns_europe_adapter() -> None:
    adapter = get_region_adapter("europe")
    bundle = adapter.load_bundle_for_experiment(
        type(
            "DataConfig",
            (),
            {"loader": "demo", "start_date": "2021-01-01", "end_date": "2021-02-01", "frequency": "D"},
        )(),
        type("ModelConfig", (), {})(),
        type("SplitConfig", (), {})(),
    )
    assert bundle.metadata["region"] == "europe"
