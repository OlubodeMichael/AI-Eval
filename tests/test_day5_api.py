"""Offline tests for the cost summary route."""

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
_REQUEST = _ROOT / "config" / "cost_summary_request.example.json"
SUMMARY_PATH = "/api/v2/telemetry/cost/summary"


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Provide a client that does not call a configured target."""

    app.dependency_overrides[get_settings] = lambda: _settings()
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_cost_summary_returns_decimal_strings_and_enriched_records(
    client: TestClient,
) -> None:
    """The example request prices both observed operations."""

    response = client.post(SUMMARY_PATH, json=json.loads(_REQUEST.read_text()))

    assert response.status_code == 200
    payload = response.json()
    report = payload["report"]
    assert report["application"]["known_subtotal_usd"] == "0.006"
    assert report["judges"]["known_subtotal_usd"] == "0.00028"
    assert report["combined"]["complete_total_usd"] == "0.00628"
    assert report["combined"]["priced_operations"] == 2
    cost = payload["records"][0]["application_telemetry"]["cost"]
    assert cost["amount_usd"] == "0.006"
    assert cost["source"] == "estimated"
    assert cost["currency"] == "USD"
    judge_cost = payload["records"][0]["results"][0]["judge_telemetry"]["cost"]
    assert judge_cost["amount_usd"] == "0.00028"


def test_cost_summary_reuses_the_connector_access_key() -> None:
    """A configured access key is required and is not echoed."""

    body = json.loads(_REQUEST.read_text())
    app.dependency_overrides[get_settings] = lambda: _settings(
        access_key=SecretStr("local-key"),
    )
    try:
        protected = TestClient(app)
        denied = protected.post(
            SUMMARY_PATH,
            json=body,
            headers={"X-AI-Eval-Key": "wrong-key"},
        )
        allowed = protected.post(
            SUMMARY_PATH,
            json=body,
            headers={"X-AI-Eval-Key": "local-key"},
        )
    finally:
        app.dependency_overrides.clear()

    assert denied.status_code == 401
    assert "local-key" not in denied.text
    assert allowed.status_code == 200


def test_cost_summary_rejects_extra_fields_and_stays_registered(
    client: TestClient,
) -> None:
    """Caller-supplied prices cannot add an outbound target URL."""

    body = json.loads(_REQUEST.read_text())
    body["target_url"] = "http://127.0.0.1/ask"
    response = client.post(SUMMARY_PATH, json=body)
    paths = app.openapi()["paths"]

    assert response.status_code == 422
    assert SUMMARY_PATH in paths
    assert "/api/v2/connectors/http/collect" in paths
    assert "/api/v2/telemetry/usage/summary" in paths
