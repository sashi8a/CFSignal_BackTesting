"""Load and normalize saved run artifacts for visualization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(slots=True)
class AssetDashboardData:
    asset: str
    comparison: pd.DataFrame
    weights: pd.DataFrame
    market_metrics: dict[str, dict[str, float]]


@dataclass(slots=True)
class RunDashboardData:
    run_directory: Path
    config: dict[str, Any]
    metadata: dict[str, Any]
    forecast_metrics: dict[str, Any]
    market_results: dict[str, dict[str, dict[str, float]]]
    viz_metadata: dict[str, Any]
    forecasts: pd.DataFrame
    assets: dict[str, AssetDashboardData]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_with_date(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
        return frame.sort_values("date")
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        return frame.sort_values("timestamp")

    fallback_columns = [column for column in frame.columns if column.startswith("Unnamed:")]
    if fallback_columns:
        frame = frame.rename(columns={fallback_columns[0]: "date"})
        frame["date"] = pd.to_datetime(frame["date"])
        return frame.sort_values("date")

    raise ValueError(f"Could not determine time column for {path}")


def _load_asset_data(run_directory: Path, asset: str, market_results: dict[str, dict[str, dict[str, float]]]) -> AssetDashboardData:
    viz_bundle_path = run_directory / f"viz_bundle_{asset}.csv"
    if viz_bundle_path.exists():
        comparison = _read_csv_with_date(viz_bundle_path)
    else:
        active_equity = _read_csv_with_date(run_directory / f"equity_curve_{asset}.csv").rename(columns={"equity_curve": "active_equity_curve"})
        active_returns = _read_csv_with_date(run_directory / f"portfolio_returns_{asset}.csv").rename(columns={"portfolio_returns": "active_portfolio_returns"})
        comparison = active_equity.merge(active_returns, on="date", how="inner")

    weights = _read_csv_with_date(run_directory / f"weights_{asset}.csv")
    return AssetDashboardData(
        asset=asset,
        comparison=comparison,
        weights=weights,
        market_metrics=market_results[asset],
    )


def load_run_dashboard(run_directory: str | Path) -> RunDashboardData:
    run_path = Path(run_directory)
    if not run_path.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_path}")

    config = _read_json(run_path / "config.json")
    metadata = _read_json(run_path / "metadata.json")
    forecast_metrics = _read_json(run_path / "forecast_metrics.json")
    market_results = _read_json(run_path / "market_results.json")
    viz_metadata_path = run_path / "viz_metadata.json"
    viz_metadata = _read_json(viz_metadata_path) if viz_metadata_path.exists() else {}
    forecasts = _read_csv_with_date(run_path / "forecasts.csv")

    assets = {
        asset: _load_asset_data(run_path, asset, market_results)
        for asset in market_results
    }

    return RunDashboardData(
        run_directory=run_path,
        config=config,
        metadata=metadata,
        forecast_metrics=forecast_metrics,
        market_results=market_results,
        viz_metadata=viz_metadata,
        forecasts=forecasts,
        assets=assets,
    )
