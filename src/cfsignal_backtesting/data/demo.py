"""Synthetic Europe dataset for architecture validation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cfsignal_backtesting.data.contracts import DatasetBundle, align_bundle


@dataclass(slots=True)
class DemoDataSpec:
    start_date: str
    end_date: str
    frequency: str = "D"
    seed: int = 7


def generate_demo_europe_dataset(spec: DemoDataSpec) -> DatasetBundle:
    rng = np.random.default_rng(spec.seed)
    index = pd.date_range(spec.start_date, spec.end_date, freq=spec.frequency)
    steps = np.arange(len(index))

    annual_cycle = np.sin((2.0 * math.pi * steps) / 365.0)
    weekly_cycle = np.cos((2.0 * math.pi * steps) / 7.0)

    wind_capacity = np.clip(0.48 + 0.14 * annual_cycle + 0.04 * weekly_cycle + rng.normal(0, 0.03, len(index)), 0.05, 0.95)
    solar_capacity = np.clip(0.42 - 0.20 * annual_cycle + rng.normal(0, 0.025, len(index)), 0.01, 0.97)

    weather_regime = 0.6 * annual_cycle + 0.3 * weekly_cycle + rng.normal(0, 0.08, len(index))
    power_price_signal = 0.5 - wind_capacity + 0.25 * rng.normal(0, 1.0, len(index))

    renewable_returns = 0.0004 + 0.0030 * (wind_capacity - 0.5) + 0.0015 * (solar_capacity - 0.45) + rng.normal(0, 0.01, len(index))
    fossil_returns = 0.0003 - 0.0022 * (wind_capacity - 0.5) + 0.0010 * power_price_signal + rng.normal(0, 0.011, len(index))
    cash_returns = np.full(len(index), 0.00003)

    features = pd.DataFrame(
        {
            "weather_regime": weather_regime,
            "power_price_signal": power_price_signal,
            "wind_lag_1": pd.Series(wind_capacity, index=index).shift(1).bfill(),
            "solar_lag_1": pd.Series(solar_capacity, index=index).shift(1).bfill(),
        },
        index=index,
    )
    targets = pd.DataFrame(
        {
            "wind_capacity_factor": wind_capacity,
            "solar_capacity_factor": solar_capacity,
        },
        index=index,
    )
    prices = pd.DataFrame(
        {
            "renewables_proxy": 100.0 * np.cumprod(1.0 + renewable_returns),
            "fossil_proxy": 100.0 * np.cumprod(1.0 + fossil_returns),
            "cash_proxy": 100.0 * np.cumprod(1.0 + cash_returns),
        },
        index=index,
    )

    bundle = DatasetBundle(
        features=features,
        targets=targets,
        prices=prices,
        metadata={
            "region": "europe",
            "source": "synthetic_demo",
            "note": "Synthetic dataset for architecture validation only.",
        },
    )
    return align_bundle(bundle)
