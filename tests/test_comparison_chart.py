import pandas as pd
import pytest

from spendiq.analytics.charts import category_comparison_figure
from spendiq.analytics.comparison import category_comparison
from spendiq.config import TRANSACTION_COLUMNS


def make_df(rows):
    return pd.DataFrame(rows, columns=TRANSACTION_COLUMNS)


@pytest.fixture
def sample_df():
    return make_df(
        [
            ["2025-01-10", "Pizza", 200.0, "expense", "Food & Dining"],
            ["2025-01-15", "Vegetables", 100.0, "expense", "Groceries"],
            ["2025-02-10", "Burger", 300.0, "expense", "Food & Dining"],
            ["2025-02-12", "Bus pass", 50.0, "expense", "Transport"],
        ]
    )


def test_figure_has_one_horizontal_trace_per_month(sample_df):
    data = category_comparison(sample_df, "2025-01", "2025-02")
    fig = category_comparison_figure(data, "2025-01", "2025-02")
    assert [t.name for t in fig.data] == ["2025-01", "2025-02"]
    assert all(t.orientation == "h" for t in fig.data)
    assert list(fig.data[0].y) == ["Food & Dining", "Transport", "Groceries"]
    assert list(fig.data[0].x) == [200.0, 0.0, 100.0]
    assert list(fig.data[1].x) == [300.0, 50.0, 0.0]


def test_figure_empty_shows_message():
    data = category_comparison(make_df([]), "2025-01", "2025-02")
    fig = category_comparison_figure(data, "2025-01", "2025-02")
    assert len(fig.data) == 0
    assert len(fig.layout.annotations) == 1


def test_figure_missing_columns_raises():
    with pytest.raises(ValueError):
        category_comparison_figure(pd.DataFrame({"category": ["Food"]}), "2025-01", "2025-02")