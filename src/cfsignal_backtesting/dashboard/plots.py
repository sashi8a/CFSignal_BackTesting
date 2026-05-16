"""Plotly figures for the backtest dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cfsignal_backtesting.dashboard.loader import AssetDashboardData, RunDashboardData


def _truncate_to_date(frame: pd.DataFrame, selected_date: pd.Timestamp, date_column: str = "date") -> pd.DataFrame:
    truncated = frame.copy()
    truncated[date_column] = pd.to_datetime(truncated[date_column])
    return truncated.loc[truncated[date_column] <= selected_date].copy()


def _line_mode(frame: pd.DataFrame) -> str:
    return "lines+markers" if len(frame) <= 2 else "lines"


def build_signal_figure(
    run_data: RunDashboardData,
    asset_data: AssetDashboardData,
    selected_date: pd.Timestamp,
) -> go.Figure:
    forecasts = run_data.forecasts.copy()
    forecasts = forecasts.rename(columns={"timestamp": "date"})
    if "date" not in forecasts.columns:
        forecasts["date"] = pd.to_datetime(forecasts["timestamp"])
    forecasts["date"] = pd.to_datetime(forecasts["date"])
    forecasts = _truncate_to_date(forecasts, selected_date)

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=forecasts["date"],
            y=forecasts["predicted_value"],
            mode=_line_mode(forecasts),
            name="Predicted CFR",
            line={"color": "#0a7f5a", "width": 2},
        )
    )
    comparison = _truncate_to_date(asset_data.comparison, selected_date)
    if "actual_value" in comparison.columns:
        figure.add_trace(
            go.Scatter(
                x=comparison["date"],
                y=comparison["actual_value"],
                mode=_line_mode(comparison),
                name="Actual CFR",
                line={"color": "#5b7c99", "width": 1.5},
            )
        )
    threshold = comparison["threshold"].dropna()
    if not threshold.empty:
        figure.add_hline(y=float(threshold.iloc[0]), line_dash="dash", line_color="#d95f02", annotation_text="Threshold")

    selected_row = forecasts.loc[forecasts["date"] == selected_date]
    if not selected_row.empty:
        figure.add_trace(
            go.Scatter(
                x=selected_row["date"],
                y=selected_row["predicted_value"],
                mode="markers",
                name="Selected date",
                marker={"size": 10, "color": "#111111"},
            )
        )
    figure.update_layout(title="Signal", xaxis_title="Date", yaxis_title="Aggregated CFR", hovermode="x unified")
    return figure


def build_allocation_figure(asset_data: AssetDashboardData, selected_date: pd.Timestamp) -> go.Figure:
    weights = _truncate_to_date(asset_data.weights, selected_date)
    risk_asset = [column for column in weights.columns if column not in {"date", "cash_proxy"}][0]

    figure = go.Figure()
    mode = _line_mode(weights)
    figure.add_trace(go.Scatter(x=weights["date"], y=weights[risk_asset], mode=mode, stackgroup="one", name=risk_asset, line={"color": "#0a7f5a"}))
    figure.add_trace(go.Scatter(x=weights["date"], y=weights["cash_proxy"], mode=mode, stackgroup="one", name="cash_proxy", line={"color": "#bdbdbd"}))

    selected_row = weights.loc[weights["date"] == selected_date]
    if not selected_row.empty:
        figure.add_vline(x=selected_date, line_dash="dot", line_color="#111111")
    figure.update_layout(title="Allocation", xaxis_title="Date", yaxis_title="Weight", hovermode="x unified", yaxis={"range": [0, 1]})
    return figure


def build_performance_figure(asset_data: AssetDashboardData, selected_date: pd.Timestamp) -> go.Figure:
    comparison = _truncate_to_date(asset_data.comparison, selected_date)
    risk_asset = [column for column in asset_data.weights.columns if column not in {"date", "cash_proxy"}][0]
    figure = go.Figure()
    mode = _line_mode(comparison)
    figure.add_trace(go.Scatter(x=comparison["date"], y=comparison["active_equity_curve"], mode=mode, name="Active", line={"color": "#0a7f5a", "width": 2}))
    if "buy_and_hold_equity_curve" in comparison.columns:
        figure.add_trace(go.Scatter(x=comparison["date"], y=comparison["buy_and_hold_equity_curve"], mode=mode, name="Buy and hold", line={"color": "#1f77b4"}))
    if "all_cash_equity_curve" in comparison.columns:
        figure.add_trace(go.Scatter(x=comparison["date"], y=comparison["all_cash_equity_curve"], mode=mode, name="All cash", line={"color": "#8c8c8c"}))
    action_series = np.where(comparison["position_state"].eq("risk_on"), 1.0, -1.0)
    figure.add_trace(
        go.Scatter(
            x=comparison["date"],
            y=action_series,
            mode=mode,
            name=f"{risk_asset} action",
            yaxis="y2",
            line={"color": "#6a3d9a", "width": 2, "shape": "hv"},
            opacity=0.65,
        )
    )
    figure.add_vline(x=selected_date, line_dash="dot", line_color="#111111")
    figure.update_layout(
        title="Performance",
        xaxis_title="Date",
        yaxis_title="Portfolio Value",
        yaxis2={
            "title": "Action",
            "overlaying": "y",
            "side": "right",
            "range": [-1.2, 1.2],
            "tickvals": [-1, 1],
            "ticktext": ["Cash", risk_asset],
        },
        hovermode="x unified",
    )
    return figure


def build_returns_figure(asset_data: AssetDashboardData, selected_date: pd.Timestamp, rolling_window: int = 21) -> go.Figure:
    comparison = _truncate_to_date(asset_data.comparison, selected_date)
    risk_asset = [column for column in asset_data.weights.columns if column not in {"date", "cash_proxy"}][0]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=comparison["date"],
            y=comparison["active_portfolio_returns"].rolling(rolling_window).mean(),
            mode=_line_mode(comparison),
            name=f"Active {rolling_window}D avg",
            line={"color": "#0a7f5a"},
        )
    )
    if "buy_and_hold_portfolio_returns" in comparison.columns:
        figure.add_trace(
            go.Scatter(
                x=comparison["date"],
                y=comparison["buy_and_hold_portfolio_returns"].rolling(rolling_window).mean(),
                mode=_line_mode(comparison),
                name=f"Buy and hold {rolling_window}D avg",
                line={"color": "#1f77b4"},
            )
        )
    action_series = np.where(comparison["position_state"].eq("risk_on"), 1.0, -1.0)
    figure.add_trace(
        go.Scatter(
            x=comparison["date"],
            y=action_series,
            mode=_line_mode(comparison),
            name=f"{risk_asset} action",
            yaxis="y2",
            line={"color": "#6a3d9a", "width": 2, "shape": "hv"},
            opacity=0.65,
        )
    )
    figure.add_vline(x=selected_date, line_dash="dot", line_color="#111111")
    figure.update_layout(
        title="Returns",
        xaxis_title="Date",
        yaxis_title="Rolling Mean Return",
        yaxis2={
            "title": "Action",
            "overlaying": "y",
            "side": "right",
            "range": [-1.2, 1.2],
            "tickvals": [-1, 1],
            "ticktext": ["Cash", risk_asset],
        },
        hovermode="x unified",
    )
    return figure


def build_signal_action_figure(asset_data: AssetDashboardData, selected_date: pd.Timestamp) -> go.Figure:
    comparison = _truncate_to_date(asset_data.comparison, selected_date)
    risk_asset = [column for column in asset_data.weights.columns if column not in {"date", "cash_proxy"}][0]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=comparison["date"],
            y=comparison["predicted_value"],
            mode=_line_mode(comparison),
            name="Predicted CFR",
            line={"color": "#0a7f5a", "width": 2},
        )
    )

    if "threshold" in comparison.columns and comparison["threshold"].notna().any():
        threshold_value = float(comparison["threshold"].dropna().iloc[0])
        figure.add_hline(y=threshold_value, line_dash="dash", line_color="#d95f02", annotation_text="Threshold")

    action_series = np.where(comparison["position_state"].eq("risk_on"), 1.0, -1.0)
    figure.add_trace(
        go.Scatter(
            x=comparison["date"],
            y=action_series,
            mode="lines",
            name=f"{risk_asset} action",
            yaxis="y2",
            line={"color": "#6a3d9a", "width": 2, "shape": "hv"},
            opacity=0.8,
        )
    )

    selected_row = comparison.loc[comparison["date"] == selected_date]
    if not selected_row.empty:
        figure.add_trace(
            go.Scatter(
                x=selected_row["date"],
                y=selected_row["predicted_value"],
                mode="markers",
                name="Selected date",
                marker={"size": 10, "color": "#111111"},
            )
        )

    figure.update_layout(
        title="Signal and Strategy Action",
        xaxis_title="Date",
        yaxis={"title": "Predicted CFR"},
        yaxis2={
            "title": f"{risk_asset} action",
            "overlaying": "y",
            "side": "right",
            "range": [-1.2, 1.2],
            "tickvals": [-1, 1],
            "ticktext": ["Cash", risk_asset],
        },
        hovermode="x unified",
    )
    return figure
