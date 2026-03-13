"""
Unit tests for the SQL execution accuracy engine.

These run against an in-memory SQLite database — no GPU, no model required.
"""

import sqlite3
import tempfile
from pathlib import Path

import pytest

from src.evaluation.executor import compare_results, _normalize_result_set


@pytest.fixture
def db_path(tmp_path):
    """Create a simple test database."""
    db = tmp_path / "test.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, amount REAL, status TEXT)")
    conn.executemany(
        "INSERT INTO orders VALUES (?, ?, ?)",
        [(1, 10.0, "pending"), (2, 20.5, "active"), (3, 5.0, "pending")],
    )
    conn.commit()
    conn.close()
    return db


def test_exact_match(db_path):
    result = compare_results(
        db_path,
        predicted_sql="SELECT status FROM orders WHERE id = 1",
        gold_sql="SELECT status FROM orders WHERE id = 1",
    )
    assert result["exact_match"] is True
    assert result["predicted_valid"] is True


def test_semantically_equivalent(db_path):
    """Two syntactically different queries that return the same result."""
    result = compare_results(
        db_path,
        predicted_sql="SELECT SUM(amount) FROM orders WHERE status = 'pending'",
        gold_sql="SELECT SUM(amount) FROM orders WHERE status != 'active'",
    )
    assert result["exact_match"] is True


def test_wrong_result(db_path):
    result = compare_results(
        db_path,
        predicted_sql="SELECT * FROM orders WHERE id = 1",
        gold_sql="SELECT * FROM orders WHERE id = 2",
    )
    assert result["exact_match"] is False
    assert result["predicted_valid"] is True


def test_invalid_sql(db_path):
    result = compare_results(
        db_path,
        predicted_sql="SELEKT broken sql here",
        gold_sql="SELECT id FROM orders LIMIT 1",
    )
    assert result["exact_match"] is False
    assert result["predicted_valid"] is False
    assert result["predicted_error"] is not None


def test_order_independence(db_path):
    """Result sets should match regardless of row order."""
    result = compare_results(
        db_path,
        predicted_sql="SELECT id FROM orders ORDER BY id ASC",
        gold_sql="SELECT id FROM orders ORDER BY id DESC",
    )
    assert result["exact_match"] is True


def test_numeric_normalization():
    """1 and 1.0 and '1' should all compare equal."""
    s1 = _normalize_result_set([(1,), (2,)])
    s2 = _normalize_result_set([(1.0,), (2.0,)])
    assert s1 == s2


def test_null_handling(db_path):
    result = compare_results(
        db_path,
        predicted_sql="SELECT id FROM orders WHERE status IS NULL",
        gold_sql="SELECT id FROM orders WHERE status IS NULL",
    )
    assert result["exact_match"] is True
    assert result["predicted_rows"] == 0
    assert result["gold_rows"] == 0
