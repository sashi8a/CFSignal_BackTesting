"""YAML config loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from cfsignal_backtesting.config.models import (
    BacktestConfig,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    RunConfig,
    SplitConfig,
    StrategyConfig,
)


def _merge_dataclass(dataclass_type: type, values: dict[str, Any] | None) -> Any:
    payload = values or {}
    return dataclass_type(**payload)


def load_experiment_config(path: Path) -> ExperimentConfig:
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    return ExperimentConfig(
        data=_merge_dataclass(DataConfig, raw.get("data")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        strategy=_merge_dataclass(StrategyConfig, raw.get("strategy")),
        backtest=_merge_dataclass(BacktestConfig, raw.get("backtest")),
        split=_merge_dataclass(SplitConfig, raw.get("split")),
        run=_merge_dataclass(RunConfig, raw.get("run")),
    )
