"""Plotly figure builders for the dashboard.

DataFrame in, plotly Figure out. No Streamlit and no SQL in this module.
"""

import pandas as pd
import plotly.graph_objects as go

CURRENCY = "₹"
INCOME_COLOR = "#2e7d32"
EXPENSE_COLOR = "#c62828"
SAVINGS_COLOR = "#1565c0"
CUMULATIVE_COLOR = "#6a1b9a"
BASELINE_COLOR = "#9e9e9e"

def _check_columns(df: pd.DataFrame, required: list) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _empty_figure(message: str) -> go.Figure:
    """A figure with only a centred message, used when there is no data."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 16},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=350)
    return fig


def income_vs_expense_figure(trend_df: pd.DataFrame) -> go.Figure:
    """Grouped bars: income and expenses for each month.

    Expects the output of dashboard_data.savings_trend().
    """
    _check_columns(trend_df, ["month", "income", "expenses"])
    if trend_df.empty:
        return _empty_figure("No data for the selected period")

    fig = go.Figure()
    fig.add_bar(
        x=trend_df["month"],
        y=trend_df["income"],
        name="Income",
        marker_color=INCOME_COLOR,
        hovertemplate=f"%{{x}}<br>Income: {CURRENCY}%{{y:,.2f}}<extra></extra>",
    )
    fig.add_bar(
        x=trend_df["month"],
        y=trend_df["expenses"],
        name="Expenses",
        marker_color=EXPENSE_COLOR,
        hovertemplate=f"%{{x}}<br>Expenses: {CURRENCY}%{{y:,.2f}}<extra></extra>",
    )
    fig.update_layout(
        barmode="group",
        title="Income vs Expenses (monthly)",
        xaxis_title="Month",
        yaxis_title=f"Amount ({CURRENCY})",
        legend_title_text="",
        height=420,
    )
    return fig


def savings_trend_figure(trend_df: pd.DataFrame) -> go.Figure:
    """Two lines: savings each month and cumulative savings.

    Expects the output of dashboard_data.savings_trend().
    """
    _check_columns(trend_df, ["month", "savings", "cumulative_savings"])
    if trend_df.empty:
        return _empty_figure("No data for the selected period")

    fig = go.Figure()
    fig.add_scatter(
        x=trend_df["month"],
        y=trend_df["savings"],
        mode="lines+markers",
        name="Monthly savings",
        line={"color": SAVINGS_COLOR},
        hovertemplate=f"%{{x}}<br>Savings: {CURRENCY}%{{y:,.2f}}<extra></extra>",
    )
    fig.add_scatter(
        x=trend_df["month"],
        y=trend_df["cumulative_savings"],
        mode="lines+markers",
        name="Cumulative savings",
        line={"color": CUMULATIVE_COLOR, "dash": "dash"},
        hovertemplate=f"%{{x}}<br>Cumulative: {CURRENCY}%{{y:,.2f}}<extra></extra>",
    )
    fig.update_layout(
        title="Savings trend",
        xaxis_title="Month",
        yaxis_title=f"Amount ({CURRENCY})",
        legend_title_text="",
        height=420,
    )
    return fig


def category_spending_figure(category_df: pd.DataFrame) -> go.Figure:
    """Horizontal bars: total expense per category, biggest on top.

    Expects the output of dashboard_data.category_spending().
    """
    _check_columns(category_df, ["category", "amount"])
    if category_df.empty:
        return _empty_figure("No expenses for the selected period")

    fig = go.Figure()
    fig.add_bar(
        x=category_df["amount"],
        y=category_df["category"],
        orientation="h",
        marker_color=EXPENSE_COLOR,
        hovertemplate=f"%{{y}}<br>{CURRENCY}%{{x:,.2f}}<extra></extra>",
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(
        title="Spending by category",
        xaxis_title=f"Amount ({CURRENCY})",
        yaxis_title="",
        height=max(350, 40 * len(category_df) + 120),
    )
    return fig


def category_comparison_figure(
    comparison_df: pd.DataFrame, baseline_month: str, current_month: str
    )-> go.Figure:
    """Grouped horizontal bars: expense per category in two months.

    Expects the output of comparison.category_comparison() and keeps its
    order, so the biggest increase is on top.
    """
    _check_columns(comparison_df, ["category", "baseline", "current"])
    if comparison_df.empty:
        return _empty_figure("No expenses in either month")

    fig = go.Figure()
    fig.add_bar(
        x=comparison_df["baseline"],
        y=comparison_df["category"],
        orientation="h",
        name=baseline_month,
        marker_color=BASELINE_COLOR,
        hovertemplate=f"%{{y}}<br>{baseline_month}: {CURRENCY}%{{x:,.2f}}<extra></extra>",
    )
    fig.add_bar(
        x=comparison_df["current"],
        y=comparison_df["category"],
        orientation="h",
        name=current_month,
        marker_color=EXPENSE_COLOR,
        hovertemplate=f"%{{y}}<br>{current_month}: {CURRENCY}%{{x:,.2f}}<extra></extra>",
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(
        barmode="group",
        title=f"Spending by category: {baseline_month} vs {current_month}",
        xaxis_title=f"Amount ({CURRENCY})",
        yaxis_title="",
        legend_title_text="",
        height=max(400, 60 * len(comparison_df) + 120),
    )
    return fig
