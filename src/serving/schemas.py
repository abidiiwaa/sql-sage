"""Pydantic request/response schemas for the FastAPI serving layer."""

from typing import Literal
from pydantic import BaseModel, Field


class SQLRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Natural language question to convert to SQL.",
        examples=["What is the total revenue per product category?"],
    )
    schema: str = Field(
        ...,
        description="CREATE TABLE statements describing the database schema.",
        examples=["CREATE TABLE orders (id INTEGER PRIMARY KEY, amount REAL, status TEXT);"],
    )
    dialect: Literal["sqlite", "postgresql", "mysql"] = Field(
        default="sqlite",
        description="SQL dialect. Currently sqlite is fully supported.",
    )
    max_new_tokens: int = Field(
        default=256,
        ge=16,
        le=512,
        description="Maximum tokens to generate.",
    )


class SQLResponse(BaseModel):
    sql: str = Field(description="Generated SQL query.")
    is_valid: bool = Field(description="Whether the SQL is syntactically valid (via sqlglot).")
    dialect: str
    latency_ms: float = Field(description="End-to-end inference latency in milliseconds.")
    tokens_generated: int
    model_version: str
    request_id: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    device: str


class ErrorResponse(BaseModel):
    detail: str
    request_id: str
