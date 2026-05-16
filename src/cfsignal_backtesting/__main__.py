"""CLI entrypoint for running configured experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from .experiments.runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a CFSignal backtest experiment.")
    parser.add_argument("--config", required=True, help="Path to a YAML experiment config.")
    args = parser.parse_args()

    result = run_experiment(Path(args.config))
    print(f"Run directory: {result.run_directory}")
    print(f"Strategy total return: {result.portfolio_metrics['total_return']:.4f}")
    print(f"Strategy Sharpe ratio: {result.portfolio_metrics['sharpe_ratio']:.4f}")


if __name__ == "__main__":
    main()
