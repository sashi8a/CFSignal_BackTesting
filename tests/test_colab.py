from __future__ import annotations

from pathlib import Path

import pandas as pd

from cfsignal_backtesting.colab import run_colab_experiment


def test_colab_experiment_runs_on_minimal_csv_inputs(tmp_path: Path) -> None:
    forecast_path = tmp_path / "forecast.csv"
    history_path = tmp_path / "history.csv"
    inrg_path = tmp_path / "INRG.csv"

    pd.DataFrame(
        {
            "date": ["2019-03-01", "2019-03-01", "2019-03-04", "2019-03-04"],
            "country": ["AL", "AT", "AL", "AT"],
            "predicted_cfr": [0.20, 0.30, 0.10, 0.40],
            "actual_cfr": [0.18, 0.28, 0.12, 0.35],
        }
    ).to_csv(forecast_path, index=False)
    pd.DataFrame(
        {
            "date": ["2019-02-27", "2019-02-27", "2019-02-28", "2019-02-28"],
            "country": ["AL", "AT", "AL", "AT"],
            "actual_cfr": [0.20, 0.40, 0.30, 0.50],
        }
    ).to_csv(history_path, index=False)
    pd.DataFrame({"Date": ["2019-03-01", "2019-03-04"], "Adj Close": [100.0, 101.0]}).to_csv(inrg_path, index=False)

    result = run_colab_experiment(
        forecast_path=forecast_path,
        history_path=history_path,
        market_paths={"INRG": inrg_path},
        backtest_start_date="2019-03-01",
        backtest_end_date="2019-03-04",
        upper_threshold=0.24,
    )

    assert "INRG" in result.assets
    bundle = result.assets["INRG"]
    assert bundle.comparison["date"].min() == pd.Timestamp("2019-03-01")
    assert "active_equity_curve" in bundle.comparison.columns
    assert bundle.portfolio_metrics["total_return"] >= -1.0
