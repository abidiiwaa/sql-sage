"""
Schema serialization with schema linking.

Two responsibilities:
1. Convert a raw CREATE TABLE schema string into a clean, normalized form.
2. Schema linking: when a schema has many tables, rank them by relevance to
   the question using BM25 and keep only the top-k within the token budget.
   This prevents prompt truncation on large databases and is a key quality
   differentiator vs tutorials that naively dump the full schema.

References:
- RESDSQL (Li et al., 2023): schema linking via relevance ranking
- DIN-SQL (Pourreza & Rafiei, 2023): schema filter step
"""

import re
import sqlite3
import math
from collections import Counter
from pathlib import Path


# ---------------------------------------------------------------------------
# BM25 schema linker
# ---------------------------------------------------------------------------

class BM25SchemaLinker:
    """
    Lightweight BM25 ranker to select the most question-relevant tables.
    No external dependencies — uses only stdlib.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def _tokenize(self, text: str) -> list[str]:
        return re.sub(r"[^a-z0-9_]", " ", text.lower()).split()

    def rank_tables(
        self, question: str, tables: dict[str, str], max_tables: int = 10
    ) -> list[str]:
        """
        Rank table names by relevance to the question.

        Args:
            question: The natural language question.
            tables: Dict of {table_name: create_table_sql}.
            max_tables: Maximum tables to return.

        Returns:
            List of table names sorted by relevance (most relevant first).
        """
        if len(tables) <= max_tables:
            return list(tables.keys())

        q_tokens = self._tokenize(question)
        docs = {
            name: self._tokenize(f"{name} {sql}")
            for name, sql in tables.items()
        }

        # IDF
        N = len(docs)
        df: Counter = Counter()
        for tokens in docs.values():
            df.update(set(tokens))
        idf = {
            term: math.log((N - df[term] + 0.5) / (df[term] + 0.5) + 1)
            for term in df
        }

        avg_dl = sum(len(t) for t in docs.values()) / max(N, 1)

        scores: dict[str, float] = {}
        for name, tokens in docs.items():
            dl = len(tokens)
            tf = Counter(tokens)
            score = 0.0
            for term in q_tokens:
                if term not in idf:
                    continue
                freq = tf[term]
                score += idf[term] * (
                    freq * (self.k1 + 1)
                    / (freq + self.k1 * (1 - self.b + self.b * dl / avg_dl))
                )
            scores[name] = score

        ranked = sorted(scores, key=lambda n: scores[n], reverse=True)
        return ranked[:max_tables]


# ---------------------------------------------------------------------------
# Schema parser and serializer
# ---------------------------------------------------------------------------

def parse_create_statements(schema_sql: str) -> dict[str, str]:
    """
    Parse a block of CREATE TABLE statements into {table_name: full_create_sql}.
    """
    tables: dict[str, str] = {}
    # Match CREATE TABLE ... ; blocks, including multi-line
    pattern = re.compile(
        r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"']?(\w+)[`\"']?\s*\(.*?\);",
        re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(schema_sql):
        table_name = match.group(1)
        tables[table_name] = match.group(0)
    return tables


def normalize_create_statement(create_sql: str) -> str:
    """
    Normalize a CREATE TABLE statement:
    - Remove inline constraints that add noise (CHECK, DEFAULT)
    - Keep column names, types, PRIMARY KEY, FOREIGN KEY (useful for joins)
    - Collapse whitespace
    """
    # Remove CHECK constraints
    create_sql = re.sub(r"CHECK\s*\(.*?\)", "", create_sql, flags=re.IGNORECASE | re.DOTALL)
    # Remove DEFAULT values
    create_sql = re.sub(r"DEFAULT\s+\S+", "", create_sql, flags=re.IGNORECASE)
    # Remove COLLATE clauses
    create_sql = re.sub(r"COLLATE\s+\w+", "", create_sql, flags=re.IGNORECASE)
    # Normalize whitespace
    create_sql = re.sub(r"\s+", " ", create_sql).strip()
    return create_sql


def add_sample_values(
    create_sql: str, table_name: str, db_path: str | Path, n_samples: int = 3
) -> str:
    """
    Append sample values to a CREATE TABLE block as a comment.
    Sample values ground the model on actual string literals in the DB
    (e.g. knowing 'status' contains 'active', 'pending', 'closed').

    This is one of the highest-ROI improvements to text-to-SQL prompting.
    """
    try:
        conn = sqlite3.connect(str(db_path), timeout=5)
        cur = conn.cursor()
        # Get column names from the table
        cur.execute(f"PRAGMA table_info({table_name})")
        columns = [row[1] for row in cur.fetchall()]
        if not columns:
            conn.close()
            return create_sql

        samples_by_col: list[str] = []
        for col in columns[:8]:  # cap at 8 columns to keep prompt concise
            try:
                cur.execute(
                    f"SELECT DISTINCT [{col}] FROM [{table_name}] "
                    f"WHERE [{col}] IS NOT NULL LIMIT {n_samples}"
                )
                vals = [str(r[0]) for r in cur.fetchall() if r[0] is not None]
                if vals:
                    samples_by_col.append(f"{col}: {', '.join(repr(v) for v in vals)}")
            except sqlite3.Error:
                continue
        conn.close()

        if samples_by_col:
            sample_comment = "-- Samples: " + " | ".join(samples_by_col)
            create_sql = create_sql.rstrip(";") + ";\n" + sample_comment
    except (sqlite3.Error, OSError):
        pass  # silently skip if DB not available (e.g. during unit tests)

    return create_sql


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_linker = BM25SchemaLinker()


def serialize_schema(
    schema_sql: str,
    question: str = "",
    db_path: str | Path | None = None,
    max_tables: int = 12,
    n_sample_values: int = 3,
) -> str:
    """
    Main entry point. Takes a raw schema string and returns a clean,
    token-efficient prompt-ready schema string.

    Args:
        schema_sql: Raw CREATE TABLE SQL (possibly many tables).
        question: The NL question — used for schema linking (BM25 ranking).
        db_path: Optional path to SQLite DB for sample value injection.
        max_tables: Maximum tables to include after schema linking.
        n_sample_values: Sample values per column to inject as comments.

    Returns:
        A clean schema string, ready to insert into the prompt.
    """
    tables = parse_create_statements(schema_sql)
    if not tables:
        # Fallback: return raw schema if parsing fails
        return schema_sql.strip()

    # Schema linking: rank tables by relevance to the question
    if question:
        ranked_names = _linker.rank_tables(question, tables, max_tables=max_tables)
    else:
        ranked_names = list(tables.keys())[:max_tables]

    # Normalize + optionally add sample values
    parts = []
    for name in ranked_names:
        stmt = normalize_create_statement(tables[name])
        if db_path:
            stmt = add_sample_values(stmt, name, db_path, n_samples=n_sample_values)
        parts.append(stmt)

    return "\n\n".join(parts)
