"""Synthetic transaction generator (development and testing only).

Everything produced here is FAKE. It lets us build and test SpendIQ
without using anybody's real bank statements.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spendiq.config import MAX_MONTHS, TRANSACTION_COLUMNS

# category -> merchants, amount range in INR, average transactions per month
EXPENSE_PROFILES = {
    "Food & Dining": {
        "merchants": ["SWIGGY", "ZOMATO", "DOMINOS", "CAFE COFFEE DAY", "MCDONALDS"],
        "amount_range": (120, 900),
        "per_month": 12,
    },
    "Groceries": {
        "merchants": ["BIGBASKET", "BLINKIT", "DMART", "RELIANCE FRESH"],
        "amount_range": (200, 3000),
        "per_month": 6,
    },
    "Transport": {
        "merchants": ["UBER", "OLA", "RAPIDO", "INDIAN OIL FUEL", "DELHI METRO"],
        "amount_range": (30, 600),
        "per_month": 14,
    },
    "Shopping": {
        "merchants": ["AMAZON", "FLIPKART", "MYNTRA", "AJIO"],
        "amount_range": (300, 5000),
        "per_month": 4,
    },
    "Entertainment": {
        "merchants": ["NETFLIX", "SPOTIFY", "BOOKMYSHOW", "PVR CINEMAS"],
        "amount_range": (99, 1200),
        "per_month": 3,
    },
    "Bills & Utilities": {
        "merchants": ["JIO RECHARGE", "AIRTEL BROADBAND", "BSES ELECTRICITY"],
        "amount_range": (199, 2500),
        "per_month": 3,
    },
    "Health": {
        "merchants": ["APOLLO PHARMACY", "1MG", "PRACTO"],
        "amount_range": (100, 2000),
        "per_month": 1.5,
    },
    "Education": {
        "merchants": ["UDEMY", "COURSERA", "CAMPUS BOOKSTORE"],
        "amount_range": (300, 3000),
        "per_month": 1,
    },
}

RENT_AMOUNT = 12000.0
RENT_DAY = 5

# Real bank statements show merchants in messy, varied formats
DESCRIPTION_TEMPLATES = ("UPI/{m}/{ref}", "POS {m} {ref}", "{m} ORDER {ref}", "{m}")


def _validate_inputs(months, start_date, monthly_salary) -> pd.Period:
    """Check inputs and return the starting month as a pandas Period."""
    if isinstance(months, bool) or not isinstance(months, int):
        raise ValueError("months must be an integer")
    if not 1 <= months <= MAX_MONTHS:
        raise ValueError(f"months must be between 1 and {MAX_MONTHS}")
    if not isinstance(monthly_salary, (int, float)) or monthly_salary <= 0:
        raise ValueError("monthly_salary must be a positive number")
    try:
        return pd.Timestamp(start_date).to_period("M")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid start_date: {start_date!r}") from exc


def _make_row(period: pd.Period, day: int, description: str,
              amount: float, txn_type: str, category: str) -> dict:
    return {
        "date": pd.Timestamp(year=period.year, month=period.month, day=day),
        "description": description,
        "amount": round(float(amount), 2),
        "type": txn_type,
        "category": category,
    }


def _make_description(rng: np.random.Generator, merchant: str) -> str:
    template = DESCRIPTION_TEMPLATES[int(rng.integers(len(DESCRIPTION_TEMPLATES)))]
    reference = int(rng.integers(1000, 999999))
    return template.format(m=merchant, ref=reference)


def generate_transactions(
    months: int = 12,
    start_date: str = "2025-01-01",
    monthly_salary: float = 65000.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate fake transactions for `months` months starting at `start_date`.

    Raises:
        ValueError: if any input is invalid.
    """
    start_period = _validate_inputs(months, start_date, monthly_salary)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for offset in range(months):
        period = start_period + offset
        days_in_month = period.days_in_month

        # Fixed monthly items
        rows.append(_make_row(period, 1, "SALARY CREDIT ACME TECH",
                              monthly_salary, "income", "Salary"))
        rows.append(_make_row(period, RENT_DAY, "HOUSE RENT TRANSFER",
                              RENT_AMOUNT, "expense", "Rent"))

        # Occasional freelance income (about 3 months in 10)
        if rng.random() < 0.3:
            rows.append(_make_row(
                period, int(rng.integers(10, days_in_month + 1)),
                "FREELANCE PAYMENT UPI", rng.uniform(2000, 8000),
                "income", "Freelance"))

        # Variable spending: random count of transactions per category
        for category, profile in EXPENSE_PROFILES.items():
            count = int(rng.poisson(profile["per_month"]))
            low, high = profile["amount_range"]
            for _ in range(count):
                merchant = profile["merchants"][int(rng.integers(len(profile["merchants"])))]
                rows.append(_make_row(
                    period,
                    int(rng.integers(1, days_in_month + 1)),
                    _make_description(rng, merchant),
                    rng.uniform(low, high),
                    "expense",
                    category,
                ))

    df = pd.DataFrame(rows, columns=TRANSACTION_COLUMNS)
    return df.sort_values(["date", "description", "amount"]).reset_index(drop=True)


def save_transactions(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a transactions DataFrame to CSV, creating folders if needed."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    return output_path
