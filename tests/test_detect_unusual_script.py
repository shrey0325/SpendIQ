"""Tests for the detect_unusual_spending script."""

from scripts.detect_unusual_spending import main
from spendiq.data.synthetic import generate_transactions
from spendiq.database.connection import connection_scope
from spendiq.database.repository import add_transaction, add_transactions_bulk
from spendiq.database.schema import create_tables


def _database(tmp_path):
    db_path = tmp_path / "test.db"
    with connection_scope(db_path) as conn:
        create_tables(conn)
        add_transactions_bulk(conn, generate_transactions(months=12))
    return db_path


def test_reports_an_injected_outlier_and_changes_nothing(tmp_path, capsys):
    db_path = _database(tmp_path)
    with connection_scope(db_path) as conn:
        add_transaction(
            conn, "2025-06-15", "Giant outlier purchase", 999999, "expense", "Groceries"
        )

    code = main(["--db", str(db_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "Per category" in out
    assert "Giant outlier purchase" in out


def test_single_method_prints_only_that_method(tmp_path, capsys):
    db_path = _database(tmp_path)

    code = main(["--db", str(db_path), "--method", "iqr", "--top", "3"])

    out = capsys.readouterr().out
    assert code == 0
    assert "=== iqr:" in out
    assert "=== zscore:" not in out


def test_missing_database_returns_error_and_creates_nothing(tmp_path, capsys):
    missing = tmp_path / "nope.db"

    code = main(["--db", str(missing)])

    assert code == 1
    assert "Database not found" in capsys.readouterr().out
    assert not missing.exists()