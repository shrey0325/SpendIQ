"""Generate a synthetic transactions CSV.

Run from the project root:
    python -m scripts.generate_synthetic_data
    python -m scripts.generate_synthetic_data --months 6 --seed 7
"""

import argparse
import sys

from spendiq.config import SAMPLE_DATA_DIR
from spendiq.data.synthetic import generate_transactions, save_transactions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic transaction data.")
    parser.add_argument("--months", type=int, default=12, help="Number of months (1-60)")
    parser.add_argument("--start-date", default="2025-01-01", help="Start date, YYYY-MM-DD")
    parser.add_argument("--salary", type=float, default=65000.0, help="Monthly salary in INR")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--output",
        default=str(SAMPLE_DATA_DIR / "synthetic_transactions.csv"),
        help="Output CSV path",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        df = generate_transactions(
            months=args.months,
            start_date=args.start_date,
            monthly_salary=args.salary,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    path = save_transactions(df, args.output)
    total_income = df.loc[df["type"] == "income", "amount"].sum()
    total_expense = df.loc[df["type"] == "expense", "amount"].sum()

    print(f"Saved {len(df)} transactions to {path}")
    print(f"Date range     : {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Total income   : {total_income:,.2f}")
    print(f"Total expenses : {total_expense:,.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
