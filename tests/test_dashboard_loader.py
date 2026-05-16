from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cfsignal_backtesting.dashboard.loader import load_run_dashboard


def test_dashboard_loader_normalizes_dates_and_assets(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    (run_dir / "config.json").write_text(json.dumps({"strategy": {"params": {"upper_threshold": 0.24}}}), encoding="utf-8")
    (run_dir / "metadata.json").write_text(json.dumps({"region": "europe"}), encoding="utf-8")
    (run_dir / "forecast_metrics.json").write_text(json.dumps({"rmse": 0.1}), encoding="utf-8")
    (run_dir / "market_results.json").write_text(
        json.dumps({"INRG": {"active_strategy": {"total_return": 0.1}, "buy_and_hold": {"total_return": 0.2}, "all_cash": {"total_return": 0.0}}}),
        encoding="utf-8",
    )
    (run_dir / "viz_metadata.json").write_text(json.dumps({"market_assets": ["INRG"]}), encoding="utf-8")

    pd.DataFrame(
        {
            "timestamp": ["2019-03-01", "2019-03-04"],
            "region": ["europe", "europe"],
            "horizon": [1, 1],
            "signal_name": ["sig", "sig"],
            "predicted_value": [0.2, 0.3],
            "confidence": [1.0, 1.0],
        }
    ).to_csv(run_dir / "forecasts.csv", index=False)
    pd.DataFrame(
        {
            "date": ["2019-03-01", "2019-03-04"],
            "predicted_value": [0.2, 0.3],
            "threshold": [0.24, 0.24],
            "active_equity_curve": [1000.0, 1010.0],
            "buy_and_hold_equity_curve": [1000.0, 1020.0],
            "all_cash_equity_curve": [1000.0, 1000.1],
            "active_portfolio_returns": [0.0, 0.01],
            "buy_and_hold_portfolio_returns": [0.0, 0.02],
            "all_cash_portfolio_returns": [0.0, 0.0001],
            "INRG_weight": [0.0, 1.0],
            "cash_weight": [1.0, 0.0],
            "position_state": ["risk_off", "risk_on"],
            "next_day_active_return": [0.01, None],
        }
    ).to_csv(run_dir / "viz_bundle_INRG.csv", index=False)
    pd.DataFrame({"date": ["2019-03-01", "2019-03-04"], "INRG": [0.0, 1.0], "cash_proxy": [1.0, 0.0]}).to_csv(
        run_dir / "weights_INRG.csv", index=False
    )

    loaded = load_run_dashboard(run_dir)
    assert "INRG" in loaded.assets
    assert "date" in loaded.assets["INRG"].comparison.columns
    assert pd.api.types.is_datetime64_any_dtype(loaded.assets["INRG"].comparison["date"])


def test_dashboard_loader_supports_legacy_unnamed_index_columns(tmp_path: Path) -> None:
    run_dir = tmp_path / "legacy_run"
    run_dir.mkdir()

    for name, payload in {
        "config.json": {},
        "metadata.json": {},
        "forecast_metrics.json": {},
        "market_results.json": {"INRG": {"active_strategy": {}, "buy_and_hold": {}, "all_cash": {}}},
    }.items():
        (run_dir / name).write_text(json.dumps(payload), encoding="utf-8")

    pd.DataFrame(
        {
            "timestamp": ["2019-03-01"],
            "region": ["europe"],
            "horizon": [1],
            "signal_name": ["sig"],
            "predicted_value": [0.2],
            "confidence": [1.0],
        }
    ).to_csv(run_dir / "forecasts.csv", index=False)
    pd.DataFrame({"Unnamed: 0": ["2019-03-01"], "equity_curve": [1000.0]}).to_csv(run_dir / "equity_curve_INRG.csv", index=False)
    pd.DataFrame({"Unnamed: 0": ["2019-03-01"], "portfolio_returns": [0.0]}).to_csv(
        run_dir / "portfolio_returns_INRG.csv", index=False
    )
    pd.DataFrame({"Unnamed: 0": ["2019-03-01"], "INRG": [1.0], "cash_proxy": [0.0]}).to_csv(run_dir / "weights_INRG.csv", index=False)

    loaded = load_run_dashboard(run_dir)
    assert "date" in loaded.assets["INRG"].comparison.columns
