"""Tests for the evaluate_unusual_detection script."""

from scripts.evaluate_unusual_detection import main
from spendiq.data.synthetic import generate_transactions
from spendiq.database.connection import connection_scope
from spendiq.database.repository import add_transactions_bulk, count_transactions
from spendiq.database.schema import create_tables


def _database(tmp_path):
    db_path = tmp_path / "test.db"
    with connection_scope(db_path) as conn:
        create_tables(conn)
        add_transactions_bulk(conn, generate_transactions(months=12))
    return db_path


def test_prints_the_injected_test_and_writes_nothing(tmp_path, capsys):
    db_path = _database(tmp_path)
    with connection_scope(db_path) as conn:
        before = count_transactions(conn)

    code = main(["--db", str(db_path), "--multipliers", "5"])

    out = capsys.readouterr().out
    assert code == 0
    assert "INJECTED" in out
    assert "iqr" in out
    with connection_scope(db_path) as conn:
        assert count_transactions(conn) == before


def test_invalid_multiplier_returns_error(tmp_path, capsys):
    db_path = _database(tmp_path)

    code = main(["--db", str(db_path), "--multipliers", "0"])

    assert code == 1
    assert "Error:" in capsys.readouterr().out


def test_missing_database_returns_error_and_creates_nothing(tmp_path, capsys):
    missing = tmp_path / "nope.db"

    code = main(["--db", str(missing)])

    assert code == 1
    assert "Database not found" in capsys.readouterr().out
    assert not missing.exists()