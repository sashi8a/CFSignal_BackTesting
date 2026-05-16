"""Local real-data loading utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cfsignal_backtesting.config.models import DataConfig, ModelConfig, SplitConfig
from cfsignal_backtesting.data.contracts import DatasetBundle, align_bundle


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file format for {path}. Expected .csv or .parquet")


def _require_columns(frame: pd.DataFrame, columns: list[str], path: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing} in {path}")


def _load_price_series(path: Path, config: DataConfig, asset_name: str) -> pd.Series:
    frame = _read_table(path)
    _require_columns(frame, [config.price_date_column, config.price_value_column], path)
    price_frame = frame[[config.price_date_column, config.price_value_column]].copy()
    price_frame[config.price_date_column] = pd.to_datetime(price_frame[config.price_date_column], format="mixed", errors="raise")
    price_frame = price_frame.rename(columns={config.price_date_column: "timestamp", config.price_value_column: asset_name})
    price_frame = price_frame.drop_duplicates(subset="timestamp").set_index("timestamp").sort_index()
    return price_frame[asset_name].astype(float)


def build_real_local_bundle(data_config: DataConfig, model_config: ModelConfig, split_config: SplitConfig) -> DatasetBundle:
    if not data_config.forecast_path:
        raise ValueError("data.forecast_path is required for loader=real_local")
    if not data_config.history_path:
        raise ValueError("data.history_path is required for loader=real_local")
    if not data_config.market_paths:
        raise ValueError("data.market_paths is required for loader=real_local")
    if not split_config.backtest_start_date:
        raise ValueError("split.backtest_start_date is required for loader=real_local")

    forecast_path = Path(data_config.forecast_path)
    history_path = Path(data_config.history_path)
    forecast_frame = _read_table(forecast_path)
    history_frame = _read_table(history_path)

    _require_columns(
        forecast_frame,
        [
            data_config.forecast_date_column,
            data_config.forecast_country_column,
            data_config.forecast_prediction_column,
            data_config.forecast_actual_column,
        ],
        forecast_path,
    )
    _require_columns(
        history_frame,
        [
            data_config.history_date_column,
            data_config.history_country_column,
            data_config.history_actual_column,
        ],
        history_path,
    )

    forecast_frame = forecast_frame.rename(
        columns={
            data_config.forecast_date_column: "date",
            data_config.forecast_country_column: "country",
            data_config.forecast_prediction_column: "predicted_cfr",
            data_config.forecast_actual_column: "actual_cfr",
        }
    )
    forecast_frame["date"] = pd.to_datetime(forecast_frame["date"], format="mixed", errors="raise")
    forecast_frame = forecast_frame.drop_duplicates(subset=["date", "country"]).sort_values(["date", "country"])

    history_frame = history_frame.rename(
        columns={
            data_config.history_date_column: "date",
            data_config.history_country_column: "country",
            data_config.history_actual_column: "actual_cfr",
        }
    )
    history_frame["date"] = pd.to_datetime(history_frame["date"], format="mixed", errors="raise")
    history_frame = history_frame.drop_duplicates(subset=["date", "country"]).sort_values(["date", "country"])

    backtest_start = pd.Timestamp(split_config.backtest_start_date)
    backtest_end = pd.Timestamp(split_config.backtest_end_date) if split_config.backtest_end_date else pd.Timestamp.max
    reference_end = pd.Timestamp(data_config.weight_reference_end_date) if data_config.weight_reference_end_date else backtest_start - pd.Timedelta(days=1)

    filtered_forecasts = forecast_frame[(forecast_frame["date"] >= backtest_start) & (forecast_frame["date"] <= backtest_end)].copy()
    if filtered_forecasts.empty:
        raise ValueError("No forecast rows overlap the configured backtest window.")

    weighting_history = history_frame[history_frame["date"] <= reference_end].copy()
    if weighting_history.empty:
        raise ValueError("No historical CFR rows available before the weighting reference end date.")

    country_weights = weighting_history.groupby("country")["actual_cfr"].mean()
    country_weights = country_weights[country_weights > 0]
    if country_weights.empty:
        raise ValueError("Country weights could not be computed from historical CFR data.")
    country_weights = country_weights / country_weights.sum()

    weighted_forecasts = filtered_forecasts.merge(country_weights.rename("weight"), left_on="country", right_index=True, how="inner")
    if weighted_forecasts.empty:
        raise ValueError("Forecast countries do not overlap the weighting history countries.")

    europe_signal = (
        weighted_forecasts.groupby("date", as_index=True)
        .apply(
            lambda group: pd.Series(
                {
                    "predicted_value": float((group["predicted_cfr"] * group["weight"]).sum()),
                    "actual_value": float((group["actual_cfr"] * group["weight"]).sum()),
                    "coverage": float(group["weight"].sum()),
                    "country_count": int(group["country"].nunique()),
                }
            )
        )
        .sort_index()
    )
    europe_signal["confidence"] = data_config.default_confidence

    price_series = []
    asset_order = data_config.market_asset_order or list(data_config.market_paths.keys())
    for asset_name in asset_order:
        if asset_name not in data_config.market_paths:
            raise ValueError(f"Asset {asset_name} missing from data.market_paths")
        price_series.append(_load_price_series(Path(data_config.market_paths[asset_name]), data_config, asset_name))

    prices = pd.concat(price_series, axis=1, join="inner").sort_index()
    if prices.empty:
        raise ValueError("No overlapping price dates across configured market assets.")

    aligned_index = europe_signal.index.intersection(prices.index)
    if aligned_index.empty:
        raise ValueError("No overlapping timestamps across aggregated forecasts and market prices.")

    prices = prices.loc[aligned_index].copy()
    daily_cash_return = 0.02 / 252.0
    prices[data_config.cash_asset_name] = 100.0 * (1.0 + daily_cash_return) ** np.arange(1, len(prices) + 1)

    features = europe_signal.loc[aligned_index, ["predicted_value", "confidence", "coverage", "country_count"]].copy()
    targets = europe_signal.loc[aligned_index, ["actual_value"]].rename(columns={"actual_value": model_config.target_column})

    metadata: dict[str, object] = {
        "region": data_config.region,
        "source": "real_local",
        "forecast_path": str(forecast_path),
        "history_path": str(history_path),
        "market_paths": dict(data_config.market_paths),
        "backtest_start_date": split_config.backtest_start_date,
        "backtest_end_date": split_config.backtest_end_date,
        "aggregation_method": data_config.aggregation_method,
        "weight_reference_end_date": str(reference_end.date()),
        "country_weights": {country: float(weight) for country, weight in country_weights.sort_index().items()},
    }
    return align_bundle(DatasetBundle(features=features, targets=targets, prices=prices, metadata=metadata))
