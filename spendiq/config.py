"""Central place for paths and constants used across SpendIQ."""

from pathlib import Path

# Project root = two levels up from this file (SpendIQ/spendiq/config.py -> SpendIQ/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

# Standard transaction columns used everywhere in the app
TRANSACTION_COLUMNS = ["date", "description", "amount", "type", "category"]
TRANSACTION_TYPES = ["income", "expense"]

EXPENSE_CATEGORIES = [
    "Food & Dining",
    "Groceries",
    "Transport",
    "Shopping",
    "Entertainment",
    "Bills & Utilities",
    "Health",
    "Education",
    "Rent",
]
INCOME_CATEGORIES = ["Salary", "Freelance"]

# Safety limit for the synthetic generator
MAX_MONTHS = 60
# --- Database ---
DB_PATH = DATA_DIR / "spendiq.db"

# --- Machine learning ---
MODELS_DIR = PROJECT_ROOT / "models"
CATEGORISER_MODEL_PATH = MODELS_DIR / "categoriser.joblib"
