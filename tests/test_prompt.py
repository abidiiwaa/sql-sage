"""
Unit tests for the prompt template and schema serializer.
No GPU required.
"""

import pytest

from src.model.prompt import (
    format_train_example,
    format_inference_prompt,
    extract_sql_from_output,
    RESPONSE_TEMPLATE,
)
from data.schema_serializer import (
    parse_create_statements,
    normalize_create_statement,
    serialize_schema,
    BM25SchemaLinker,
)


SAMPLE_SCHEMA = """
CREATE TABLE stadium (
  stadium_id INTEGER PRIMARY KEY,
  name TEXT,
  capacity INTEGER
);

CREATE TABLE concert (
  concert_id INTEGER PRIMARY KEY,
  stadium_id INTEGER,
  year INTEGER
);
"""

SAMPLE_QUESTION = "How many concerts were held at each stadium?"
SAMPLE_SQL = "SELECT stadium_id, COUNT(*) FROM concert GROUP BY stadium_id"


class TestPromptTemplate:
    def test_train_example_contains_sql(self):
        text = format_train_example(SAMPLE_SCHEMA, SAMPLE_QUESTION, SAMPLE_SQL)
        assert SAMPLE_SQL in text

    def test_train_example_contains_response_template(self):
        text = format_train_example(SAMPLE_SCHEMA, SAMPLE_QUESTION, SAMPLE_SQL)
        assert RESPONSE_TEMPLATE in text

    def test_inference_prompt_no_sql(self):
        prompt = format_inference_prompt(SAMPLE_SCHEMA, SAMPLE_QUESTION)
        assert SAMPLE_SQL not in prompt
        assert RESPONSE_TEMPLATE in prompt

    def test_inference_prompt_ends_at_assistant(self):
        prompt = format_inference_prompt(SAMPLE_SCHEMA, SAMPLE_QUESTION)
        # The prompt should end right after the response template
        assert prompt.endswith(RESPONSE_TEMPLATE)


class TestSQLExtraction:
    def test_extract_clean_sql(self):
        raw = "SELECT id FROM orders;"
        assert extract_sql_from_output(raw) == "SELECT id FROM orders;"

    def test_extract_strips_end_tokens(self):
        raw = "SELECT id FROM orders;<|end|>"
        sql = extract_sql_from_output(raw)
        assert "<|end|>" not in sql

    def test_extract_with_response_template_prefix(self):
        raw = f"{RESPONSE_TEMPLATE}SELECT id FROM orders;"
        sql = extract_sql_from_output(raw)
        assert "SELECT id FROM orders;" in sql

    def test_extract_stops_at_blank_line(self):
        raw = "SELECT id FROM orders;\n\nSome extra text here."
        sql = extract_sql_from_output(raw)
        assert "extra text" not in sql


class TestSchemaSerializer:
    def test_parse_two_tables(self):
        tables = parse_create_statements(SAMPLE_SCHEMA)
        assert "stadium" in tables
        assert "concert" in tables

    def test_normalize_removes_check(self):
        sql = "CREATE TABLE t (x INTEGER CHECK (x > 0));"
        norm = normalize_create_statement(sql)
        assert "CHECK" not in norm

    def test_normalize_removes_default(self):
        sql = "CREATE TABLE t (x TEXT DEFAULT 'unknown');"
        norm = normalize_create_statement(sql)
        assert "DEFAULT" not in norm

    def test_serialize_returns_string(self):
        result = serialize_schema(SAMPLE_SCHEMA, question=SAMPLE_QUESTION)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_serialize_includes_relevant_table(self):
        result = serialize_schema(SAMPLE_SCHEMA, question=SAMPLE_QUESTION)
        # Both tables are needed for this question
        assert "concert" in result.lower()


class TestBM25SchemaLinker:
    def test_keeps_all_when_under_limit(self):
        tables = {"a": "CREATE TABLE a (id INT);", "b": "CREATE TABLE b (id INT);"}
        linker = BM25SchemaLinker()
        ranked = linker.rank_tables("question", tables, max_tables=5)
        assert set(ranked) == {"a", "b"}

    def test_filters_when_over_limit(self):
        tables = {f"table_{i}": f"CREATE TABLE table_{i} (col_{i} TEXT);" for i in range(20)}
        linker = BM25SchemaLinker()
        ranked = linker.rank_tables("find revenue by product", tables, max_tables=5)
        assert len(ranked) == 5

    def test_relevance_ranking(self):
        tables = {
            "revenue": "CREATE TABLE revenue (amount REAL, product TEXT);",
            "users": "CREATE TABLE users (name TEXT, email TEXT);",
        }
        linker = BM25SchemaLinker()
        ranked = linker.rank_tables("total revenue by product", tables, max_tables=2)
        assert ranked[0] == "revenue"
