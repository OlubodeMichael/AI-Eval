"""Offline tests for the token-usage summary route."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ai_eval.api.http_routes import get_settings
from ai_eval.api.main import app
from tests.test_http_connector import _settings

SUMMARY_PATH = "/api/v2/telemetry/usage/summary"


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Provide a client that does not call a configured target."""

    app.dependency_overrides[get_settings] = lambda: _settings()
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_usage_summary_reports_application_and_judge_sections(
    client: TestClient,
) -> None:
    """The summary route returns coverage without a model call."""

    response = client.post(SUMMARY_PATH, json=_body())

    assert response.status_code == 200
    payload = response.json()
    assert payload["application"]["total_tokens"] == 160
    assert payload["application"]["total_observations"] == 1
    assert payload["application"]["requests"] == 1
    assert payload["judges"]["total_tokens"] is None
    assert payload["judges"]["requests"] == 0
    assert payload["by_model"][0]["model_name"] == "sample-model"
    assert payload["by_model"][0]["role"] == "application"
    assert payload["by_case"][0]["input"] == "What is Python?"
    assert payload["by_case"][0]["application"]["input_tokens"] == 120


def test_usage_summary_reuses_the_connector_access_key() -> None:
    """A configured access key is required and is not echoed."""

    app.dependency_overrides[get_settings] = lambda: _settings(
        access_key=SecretStr("local-key"),
    )
    try:
        protected = TestClient(app)
        denied = protected.post(
            SUMMARY_PATH,
            json=_body(),
            headers={"X-AI-Eval-Key": "wrong-key"},
        )
        allowed = protected.post(
            SUMMARY_PATH,
            json=_body(),
            headers={"X-AI-Eval-Key": "local-key"},
        )
    finally:
        app.dependency_overrides.clear()

    assert denied.status_code == 401
    assert "local-key" not in denied.text
    assert "wrong-key" not in denied.text
    assert allowed.status_code == 200


def test_usage_summary_rejects_extra_fields_and_stays_registered(
    client: TestClient,
) -> None:
    """The route accepts records only, beside the existing collect routes."""

    response = client.post(
        SUMMARY_PATH,
        json={"records": [], "target_url": "http://127.0.0.1/ask"},
    )
    paths = app.openapi()["paths"]

    assert response.status_code == 422
    assert SUMMARY_PATH in paths
    assert "/api/v2/connectors/http/collect" in paths
    assert "/api/v2/connectors/http/collect-concurrent" in paths


def _body() -> dict[str, object]:
    """Return one application record with provider-reported usage."""

    return {
        "records": [
            {
                "case": {
                    "input": "What is Python?",
                    "actual_output": "A programming language.",
                },
                "results": [],
                "application_telemetry": {
                    "model_name": "sample-model",
                    "usage": {"input_tokens": 120, "output_tokens": 40},
                },
            }
        ]
    }
