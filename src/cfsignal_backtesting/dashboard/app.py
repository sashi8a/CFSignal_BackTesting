"""Streamlit app for backtest run visualization."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from cfsignal_backtesting.dashboard.loader import load_run_dashboard
from cfsignal_backtesting.dashboard.plots import (
    build_allocation_figure,
    build_performance_figure,
    build_returns_figure,
    build_signal_action_figure,
    build_signal_figure,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run", required=True, help="Run directory to visualize.")
    return parser.parse_known_args()[0]


def main() -> None:
    import streamlit as st

    args = parse_args()
    run_data = load_run_dashboard(Path(args.run))

    st.set_page_config(page_title="CFSignal Dashboard", layout="wide")
    st.title("CFSignal Backtest Dashboard")
    st.caption(f"Run: {run_data.run_directory}")

    asset = st.sidebar.selectbox("Asset", list(run_data.assets.keys()), index=0)
    asset_data = run_data.assets[asset]

    comparison = asset_data.comparison.copy()
    min_date = comparison["date"].min().date()
    max_date = comparison["date"].max().date()
    selected_range = st.sidebar.slider("Date range", min_value=min_date, max_value=max_date, value=(min_date, max_date))
    filtered_comparison = comparison[(comparison["date"].dt.date >= selected_range[0]) & (comparison["date"].dt.date <= selected_range[1])].copy()
    filtered_weights = asset_data.weights[
        (asset_data.weights["date"].dt.date >= selected_range[0]) & (asset_data.weights["date"].dt.date <= selected_range[1])
    ].copy()
    filtered_run_data = run_data
    filtered_run_data.forecasts = run_data.forecasts[
        (pd.to_datetime(run_data.forecasts["timestamp"]).dt.date >= selected_range[0])
        & (pd.to_datetime(run_data.forecasts["timestamp"]).dt.date <= selected_range[1])
    ].copy()
    filtered_asset_data = asset_data
    filtered_asset_data.comparison = filtered_comparison
    filtered_asset_data.weights = filtered_weights

    dates = filtered_comparison["date"].dt.date.tolist()
    if not dates:
        st.error("No data in selected range.")
        return

    state_key = f"time_index::{args.run}::{asset}::{selected_range[0]}::{selected_range[1]}"
    play_key = f"play::{state_key}"
    advance_key = f"advance::{state_key}"

    if state_key not in st.session_state:
        st.session_state[state_key] = 0
    if play_key not in st.session_state:
        st.session_state[play_key] = False
    if advance_key not in st.session_state:
        st.session_state[advance_key] = False

    st.session_state[state_key] = min(st.session_state[state_key], len(dates) - 1)

    control_col1, control_col2 = st.sidebar.columns(2)
    if control_col1.button("Play"):
        st.session_state[play_key] = True
    if control_col2.button("Pause"):
        st.session_state[play_key] = False
    if st.sidebar.button("Reset to start"):
        st.session_state[state_key] = 0
        st.session_state[play_key] = False

    if st.session_state[play_key] and st.session_state[advance_key]:
        st.session_state[state_key] = min(st.session_state[state_key] + 1, len(dates) - 1)
        st.session_state[advance_key] = False

    slider_index = st.sidebar.slider("Time index", min_value=0, max_value=len(dates) - 1, key=state_key)
    play = st.session_state[play_key]
    speed_ms = st.sidebar.slider("Animation speed (ms)", min_value=100, max_value=1500, value=400, step=100)

    selected_date = pd.Timestamp(dates[slider_index])
    metrics = asset_data.market_metrics

    col1, col2, col3 = st.columns(3)
    col1.metric("Active total return", f"{metrics['active_strategy']['total_return']:.2%}")
    col2.metric("Buy and hold total return", f"{metrics['buy_and_hold']['total_return']:.2%}")
    col3.metric("Cash total return", f"{metrics['all_cash']['total_return']:.2%}")

    signal_col, action_col = st.columns(2)
    with signal_col:
        st.subheader("Signal")
        st.plotly_chart(build_signal_figure(filtered_run_data, filtered_asset_data, selected_date), use_container_width=True)
    with action_col:
        st.subheader("Signal and Action")
        st.plotly_chart(build_signal_action_figure(filtered_asset_data, selected_date), use_container_width=True)

    st.subheader("Allocation")
    st.plotly_chart(build_allocation_figure(filtered_asset_data, selected_date), use_container_width=True)

    perf_col, ret_col = st.columns(2)
    with perf_col:
        st.subheader("Performance")
        st.plotly_chart(build_performance_figure(filtered_asset_data, selected_date), use_container_width=True)
    with ret_col:
        st.subheader("Returns")
        st.plotly_chart(build_returns_figure(filtered_asset_data, selected_date), use_container_width=True)

    st.subheader("Trade interpretation")
    selected_row = filtered_asset_data.comparison.loc[filtered_asset_data.comparison["date"] == selected_date]
    if not selected_row.empty:
        row = selected_row.iloc[0]
        interpretation = pd.DataFrame(
            [
                {"field": "date", "value": selected_date.date().isoformat()},
                {"field": "predicted_value", "value": row.get("predicted_value")},
                {"field": "threshold", "value": row.get("threshold")},
                {"field": "position_state", "value": row.get("position_state")},
                {"field": "next_day_active_return", "value": row.get("next_day_active_return")},
                {"field": "active_equity_curve", "value": row.get("active_equity_curve")},
            ]
        )
        st.dataframe(interpretation, use_container_width=True, hide_index=True)

    st.subheader("Run metadata")
    st.json(
        {
            "config": run_data.config,
            "metadata": run_data.metadata,
            "forecast_metrics": run_data.forecast_metrics,
            "viz_metadata": run_data.viz_metadata,
        },
        expanded=False,
    )

    if play and slider_index < len(dates) - 1:
        time.sleep(speed_ms / 1000.0)
        st.session_state[advance_key] = True
        st.rerun()


if __name__ == "__main__":
    main()
