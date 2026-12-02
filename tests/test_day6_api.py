"""Offline tests for the performance analytics route."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ai_eval.api.http_routes import get_settings
from ai_eval.api.main import app
from tests.test_http_connector import _settings

_ROOT = Path(__file__).resolve().parents[1]
_REQUEST = _ROOT / "config" / "performance_summary_request.example.json"
SUMMARY_PATH = "/api/v2/analytics/performance/summary"


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: _settings()
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def _body() -> dict:
    return json.loads(_REQUEST.read_text())


def test_summary_returns_aggregates_without_case_text(client: TestClient) -> None:
    response = client.post(SUMMARY_PATH, json=_body())

    assert response.status_code == 200
    payload = response.json()
    assert payload["quality"]["completed_pass_rate"] == 0.6667
    assert payload["costs"]["application"]["known_subtotal_usd"] == "0.008"
    assert payload["costs"]["judges"]["known_subtotal_usd"] == "0.00028"
    per_request = {
        item["provider"]: item["cost_per_request_usd"] for item in payload["models"]
    }
    assert per_request == {"vendor-a": "0.006", "vendor-b": "0.002"}
    assert "records" not in payload
    assert "What is Python?" not in response.text
    assert "A snake." not in response.text


def test_summary_without_pricing_keeps_costs_unknown(client: TestClient) -> None:
    body = _body()
    del body["pricing"]
    del body["pricing_as_of"]

    response = client.post(SUMMARY_PATH, json=body)

    assert response.status_code == 200
    payload = response.json()
    assert payload["pricing_applied"] is False
    assert payload["costs"]["application"]["known_subtotal_usd"] is None
    assert payload["latency"]["application"]["avg_ms"] == 90.0


def test_summary_validation(client: TestClient) -> None:
    missing_date = _body()
    del missing_date["pricing_as_of"]
    extra = _body()
    extra["target_url"] = "http://127.0.0.1/ask"
    empty = _body()
    empty["records"] = []

    assert client.post(SUMMARY_PATH, json=missing_date).status_code == 422
    assert client.post(SUMMARY_PATH, json=extra).status_code == 422
    assert client.post(SUMMARY_PATH, json=empty).status_code == 422


def test_summary_requires_the_configured_access_key() -> None:
    app.dependency_overrides[get_settings] = lambda: _settings(
        access_key=SecretStr("local-key"),
    )
    try:
        protected = TestClient(app)
        denied = protected.post(SUMMARY_PATH, json=_body())
        allowed = protected.post(
            SUMMARY_PATH, json=_body(), headers={"X-AI-Eval-Key": "local-key"}
        )
    finally:
        app.dependency_overrides.clear()

    assert denied.status_code == 401
    assert "local-key" not in denied.text
    assert allowed.status_code == 200
    assert SUMMARY_PATH in app.openapi()["paths"]
