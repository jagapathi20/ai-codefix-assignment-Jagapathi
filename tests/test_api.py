# tests/test_api.py

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_check() -> None:
    """
    Basic sanity check that the API is up.
    """
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("status") == "ok"


def test_local_fix_response_schema() -> None:
    """
    Validate that /local_fix returns the expected response schema and types.
    """
    payload = {
        "language": "java",
        "cwe": "CWE-89",
        "code": 'String query = "SELECT * FROM users WHERE id = " + userId;',
    }

    resp = client.post("/local_fix", json=payload)
    assert resp.status_code == 200

    data = resp.json()

    # Top-level keys
    assert "fixed_code" in data
    assert "diff" in data
    assert "explanation" in data
    assert "model_used" in data
    assert "token_usage" in data
    assert "latency_ms" in data

    # Types
    assert isinstance(data["fixed_code"], str)
    assert isinstance(data["diff"], str)
    assert isinstance(data["explanation"], str)
    assert isinstance(data["model_used"], str)
    assert isinstance(data["latency_ms"], (int, float))

    # token_usage structure
    token_usage = data["token_usage"]
    assert isinstance(token_usage, dict)
    assert "input_tokens" in token_usage
    assert "output_tokens" in token_usage
    assert isinstance(token_usage["input_tokens"], int)
    assert isinstance(token_usage["output_tokens"], int)
    assert token_usage["input_tokens"] >= 0
    assert token_usage["output_tokens"] >= 0
