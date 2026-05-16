"""Data contracts shared across the platform."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


FORECAST_COLUMNS = [
    "timestamp",
    "region",
    "horizon",
    "signal_name",
    "predicted_value",
    "confidence",
]


@dataclass(slots=True)
class DatasetBundle:
    features: pd.DataFrame
    targets: pd.DataFrame
    prices: pd.DataFrame
    metadata: dict[str, object]


def ensure_datetime_index(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError(f"{name} must use a DatetimeIndex.")
    if frame.index.has_duplicates:
        raise ValueError(f"{name} contains duplicate timestamps.")
    return frame.sort_index()


def align_bundle(bundle: DatasetBundle) -> DatasetBundle:
    features = ensure_datetime_index(bundle.features, "features")
    targets = ensure_datetime_index(bundle.targets, "targets")
    prices = ensure_datetime_index(bundle.prices, "prices")

    common_index = features.index.intersection(targets.index).intersection(prices.index)
    if common_index.empty:
        raise ValueError("No overlapping timestamps across features, targets, and prices.")

    return DatasetBundle(
        features=features.loc[common_index].copy(),
        targets=targets.loc[common_index].copy(),
        prices=prices.loc[common_index].copy(),
        metadata=dict(bundle.metadata),
    )
