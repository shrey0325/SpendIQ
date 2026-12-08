import pandas as pd
import pytest

from spendiq.config import (
    EXPENSE_CATEGORIES,
    INCOME_CATEGORIES,
    TRANSACTION_COLUMNS,
    TRANSACTION_TYPES,
)
from spendiq.data.synthetic import generate_transactions, save_transactions


def test_has_expected_columns_and_rows():
    df = generate_transactions(months=3)
    assert list(df.columns) == TRANSACTION_COLUMNS
    assert len(df) > 0


def test_same_seed_gives_identical_data():
    first = generate_transactions(months=3, seed=1)
    second = generate_transactions(months=3, seed=1)
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_gives_different_data():
    first = generate_transactions(months=3, seed=1)
    second = generate_transactions(months=3, seed=2)
    assert not first.equals(second)


def test_amounts_are_positive():
    df = generate_transactions(months=6)
    assert (df["amount"] > 0).all()


def test_types_and_categories_are_valid():
    df = generate_transactions(months=6)
    assert set(df["type"]).issubset(TRANSACTION_TYPES)
    assert set(df.loc[df["type"] == "expense", "category"]).issubset(EXPENSE_CATEGORIES)
    assert set(df.loc[df["type"] == "income", "category"]).issubset(INCOME_CATEGORIES)


def test_covers_requested_number_of_months():
    df = generate_transactions(months=5, start_date="2025-03-15")
    assert df["date"].dt.to_period("M").nunique() == 5
    assert df["date"].min() >= pd.Timestamp("2025-03-01")


def test_one_salary_and_one_rent_per_month():
    df = generate_transactions(months=4)
    months = df["date"].dt.to_period("M")
    salary_counts = df[df["category"] == "Salary"].groupby(months).size()
    rent_counts = df[df["category"] == "Rent"].groupby(months).size()
    assert (salary_counts == 1).all() and len(salary_counts) == 4
    assert (rent_counts == 1).all() and len(rent_counts) == 4


@pytest.mark.parametrize("bad_months", [0, -1, 61, 2.5, "12", True])
def test_invalid_months_raises(bad_months):
    with pytest.raises(ValueError):
        generate_transactions(months=bad_months)


@pytest.mark.parametrize("bad_salary", [0, -100, "lots"])
def test_invalid_salary_raises(bad_salary):
    with pytest.raises(ValueError):
        generate_transactions(monthly_salary=bad_salary)


def test_invalid_start_date_raises():
    with pytest.raises(ValueError):
        generate_transactions(start_date="not-a-date")


def test_save_creates_readable_csv(tmp_path):
    df = generate_transactions(months=2)
    path = save_transactions(df, tmp_path / "nested" / "out.csv")
    assert path.exists()
    reloaded = pd.read_csv(path)
    assert len(reloaded) == len(df)
    assert list(reloaded.columns) == TRANSACTION_COLUMNS
