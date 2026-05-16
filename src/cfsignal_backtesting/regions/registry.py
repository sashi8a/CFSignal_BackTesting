"""Region registry helpers."""

from __future__ import annotations

from cfsignal_backtesting.regions.base import RegionAdapter
from cfsignal_backtesting.regions.europe import EuropeRegionAdapter


REGION_ADAPTERS: dict[str, type[RegionAdapter]] = {
    "europe": EuropeRegionAdapter,
}


def get_region_adapter(region: str) -> RegionAdapter:
    try:
        adapter_class = REGION_ADAPTERS[region]
    except KeyError as exc:
        raise ValueError(f"Unknown region adapter: {region}") from exc
    return adapter_class()
