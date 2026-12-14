"""Tests for the evaluate_categoriser script."""

from scripts.evaluate_categoriser import main
from spendiq.data.synthetic import generate_transactions
from spendiq.database.connection import connection_scope
from spendiq.database.repository import add_transactions_bulk
from spendiq.database.schema import create_tables


def test_runs_on_a_temporary_database(tmp_path, capsys):
    db_path = tmp_path / "test.db"
    with connection_scope(db_path) as conn:
        create_tables(conn)
        add_transactions_bulk(conn, generate_transactions(months=12))

    code = main(["--db", str(db_path), "--split", "merchants"])

    out = capsys.readouterr().out
    assert code == 0
    assert "Merchant keys per category" in out
    assert "held-out merchants" in out


def test_missing_database_returns_error_and_creates_nothing(tmp_path, capsys):
    missing = tmp_path / "nope.db"

    code = main(["--db", str(missing)])

    assert code == 1
    assert "Database not found" in capsys.readouterr().out
    assert not missing.exists()