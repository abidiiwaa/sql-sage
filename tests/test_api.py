"""
FastAPI endpoint integration tests.
Uses httpx's AsyncClient with the app mounted directly — no server needed.
"""

import pytest
from unittest.mock import patch, MagicMock
from httpx import AsyncClient, ASGITransport


# Patch inference module before importing app to avoid loading the model
@pytest.fixture(autouse=True)
def mock_inference():
    with patch("src.serving.app.inference") as mock:
        mock.is_loaded.return_value = True
        mock.get_device.return_value = "cpu"
        mock.generate.return_value = {
            "sql": "SELECT COUNT(*) FROM orders WHERE status = 'pending'",
            "is_valid": True,
            "latency_ms": 142.5,
            "tokens_generated": 18,
            "model_path": "outputs/merged_model",
        }
        yield mock


@pytest.fixture
async def client():
    # Import app after mocking inference
    from src.serving.app import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_health_endpoint(client):
    resp = await client.get("/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


@pytest.mark.asyncio
async def test_generate_sql_success(client):
    payload = {
        "question": "How many pending orders are there?",
        "schema": "CREATE TABLE orders (id INTEGER, status TEXT, amount REAL);",
    }
    resp = await client.post("/v1/sql/generate", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "sql" in data
    assert data["is_valid"] is True
    assert data["latency_ms"] > 0
    assert "request_id" in data


@pytest.mark.asyncio
async def test_generate_sql_returns_request_id_header(client):
    payload = {
        "question": "How many pending orders are there?",
        "schema": "CREATE TABLE orders (id INTEGER, status TEXT);",
    }
    resp = await client.post("/v1/sql/generate", json=payload)
    assert "x-request-id" in resp.headers


@pytest.mark.asyncio
async def test_generate_sql_question_too_short(client):
    payload = {"question": "Hi", "schema": "CREATE TABLE t (id INT);"}
    resp = await client.post("/v1/sql/generate", json=payload)
    assert resp.status_code == 422  # Pydantic validation error


@pytest.mark.asyncio
async def test_generate_sql_model_not_loaded(client, mock_inference):
    mock_inference.is_loaded.return_value = False
    payload = {
        "question": "How many pending orders are there?",
        "schema": "CREATE TABLE orders (id INTEGER, status TEXT);",
    }
    resp = await client.post("/v1/sql/generate", json=payload)
    assert resp.status_code == 503
