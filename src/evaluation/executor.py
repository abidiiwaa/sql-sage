"""
SQL Execution Accuracy evaluator.

Execution Accuracy (EX%) is the gold-standard metric for text-to-SQL:
run both the predicted SQL and the gold SQL against the actual database,
compare result sets. If they match → correct.

This is strictly better than Exact Match (EM) because multiple SQL queries
can express the same semantics (different column order, different joins, etc.).
EX% rewards semantic correctness rather than surface-level string matching.

Result set normalization:
- Sort rows (order-independent)
- Sort columns within rows (for SELECT * cases)
- Normalize numeric types (1 == 1.0 == "1")
- Strip trailing whitespace from strings
"""

import sqlite3
from pathlib import Path
from typing import Any

from func_timeout import func_timeout, FunctionTimedOut


TIMEOUT_SECONDS = 30


def _normalize_value(v: Any) -> str:
    """Normalize a single cell value for comparison."""
    if v is None:
        return "NULL"
    s = str(v).strip()
    # Normalize numeric representation: "1.0" → "1", "3.50" → "3.5"
    try:
        f = float(s)
        if f == int(f):
            return str(int(f))
        return str(f)
    except (ValueError, OverflowError):
        return s.lower()


def _normalize_result_set(rows: list[tuple]) -> frozenset[tuple]:
    """Convert a list of rows into a canonical, order-independent form."""
    normalized = []
    for row in rows:
        norm_row = tuple(sorted(_normalize_value(v) for v in row))
        normalized.append(norm_row)
    return frozenset(normalized)


def _execute_sql(conn: sqlite3.Connection, sql: str) -> tuple[list[tuple] | None, str | None]:
    """
    Execute a SQL query and return (rows, error).
    Returns (None, error_message) on failure.
    """
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        return rows, None
    except sqlite3.Error as e:
        return None, str(e)


def compare_results(
    db_path: str | Path,
    predicted_sql: str,
    gold_sql: str,
) -> dict:
    """
    Execute both SQL queries against the database and compare result sets.

    Returns a dict with:
        exact_match (bool): True if result sets are identical.
        predicted_valid (bool): True if predicted SQL ran without error.
        gold_valid (bool): True if gold SQL ran without error (sanity check).
        predicted_error (str | None): Error message if predicted SQL failed.
        predicted_rows (int): Number of rows in predicted result.
        gold_rows (int): Number of rows in gold result.
    """
    result = {
        "exact_match": False,
        "predicted_valid": False,
        "gold_valid": False,
        "predicted_error": None,
        "predicted_rows": 0,
        "gold_rows": 0,
    }

    # Resolve the URI once so it can be used inside the timeout thread
    db_uri = Path(db_path).as_uri() + "?mode=ro"

    def run_both():
        # Connection must be created inside the thread that uses it (SQLite thread safety)
        try:
            conn = sqlite3.connect(db_uri, uri=True, timeout=5)
        except sqlite3.OperationalError:
            conn = sqlite3.connect(str(db_path), timeout=5)
        try:
            pred_rows, pred_err = _execute_sql(conn, predicted_sql)
            gold_rows, gold_err = _execute_sql(conn, gold_sql)
        finally:
            conn.close()
        return pred_rows, pred_err, gold_rows, gold_err

    try:
        pred_rows, pred_err, gold_rows, gold_err = func_timeout(TIMEOUT_SECONDS, run_both)
    except FunctionTimedOut:
        result["predicted_error"] = "TIMEOUT"
        return result

    result["gold_valid"] = gold_err is None
    result["predicted_valid"] = pred_err is None
    result["predicted_error"] = pred_err

    if pred_rows is not None:
        result["predicted_rows"] = len(pred_rows)
    if gold_rows is not None:
        result["gold_rows"] = len(gold_rows)

    if pred_rows is not None and gold_rows is not None:
        result["exact_match"] = (
            _normalize_result_set(pred_rows) == _normalize_result_set(gold_rows)
        )

    return result
