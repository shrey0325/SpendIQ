"""Tests for the train_categoriser script."""

from spendiq.data.synthetic import generate_transactions
from spendiq.database.connection import connection_scope
from spendiq.database.repository import add_transactions_bulk
from spendiq.database.schema import create_tables
from spendiq.ml.categoriser import load_model
from scripts.train_categoriser import main


def test_trains_and_saves_model(tmp_path, capsys):
    db_path = tmp_path / "test.db"
    model_path = tmp_path / "model.joblib"
    with connection_scope(db_path) as conn:
        create_tables(conn)
        add_transactions_bulk(conn, generate_transactions(months=3))

    code = main(["--db", str(db_path), "--model", str(model_path)])

    assert code == 0
    assert model_path.is_file()
    assert load_model(model_path) is not None
    assert "Trained on" in capsys.readouterr().out


def test_missing_database_returns_error(tmp_path, capsys):
    code = main(["--db", str(tmp_path / "nope.db"), "--model", str(tmp_path / "m.joblib")])

    assert code == 1
    assert "Database not found" in capsys.readouterr().out
    assert not (tmp_path / "nope.db").exists()