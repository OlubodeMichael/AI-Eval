"""Offline tests for the HTTP application connector."""

import json
from collections.abc import Callable

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from ai_eval.adapters.http_adapter import (
    MAX_HTTP_PROMPTS,
    CapturedApplicationOutput,
    ConnectorConfigError,
    HttpCollectRequest,
    HttpConnectorSettings,
    HttpPrompt,
    attach_application_telemetry,
    collect_outputs,
)
from ai_eval.api.http_routes import get_http_client, get_settings
from ai_eval.api.main import app
from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.runner.engine import run_evaluations
from examples.demo_fastapi_ai import app as demo_app
from examples.streamlit_http_panel import prompts_from_lines

TARGET_URL = "http://127.0.0.1:8001/ask"
Handler = Callable[[httpx.Request], httpx.Response]


def _settings(**overrides: object) -> HttpConnectorSettings:
    """Return connector settings aimed at the local demo endpoint."""

    values: dict[str, object] = {
        "target_url": TARGET_URL,
        "request_field": "question",
        "response_field": "answer",
        "timeout_seconds": 20,
    }
    values.update(overrides)
    return HttpConnectorSettings.model_validate(values)


def _prompt(
    text: str = "What is Python?",
    expected_output: str | None = "Python is a programming language.",
) -> HttpPrompt:
    """Return one prompt with an optional expected answer."""

    return HttpPrompt(input=text, expected_output=expected_output)


def _client(handler: Handler) -> httpx.Client:
    """Return a client whose transport never leaves the test process."""

    return httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
    )


def _json_handler(answer: str, request_id: str | None = None) -> Handler:
    """Return a handler that echoes a flat JSON answer."""

    def handle(request: httpx.Request) -> httpx.Response:
        headers = {}
        if request_id is not None:
            headers["x-request-id"] = request_id
        return httpx.Response(
            200,
            json={"answer": answer},
            headers=headers,
        )

    return handle


def test_successful_capture_normalizes_case_and_telemetry() -> None:
    """A JSON answer becomes a case plus application telemetry."""

    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={"answer": "Python is a programming language."},
            headers={"x-request-id": " req-123 "},
        )

    result = collect_outputs(
        [_prompt()],
        _settings(),
        _client(handle),
    )

    assert len(result.captured) == 1
    assert result.errors == []
    captured = result.captured[0]
    assert captured.case.input == "What is Python?"
    assert captured.case.actual_output == "Python is a programming language."
    assert captured.case.expected_output == "Python is a programming language."
    telemetry = captured.application_telemetry
    assert telemetry.source == "http_api"
    assert telemetry.latency_ms is not None
    assert telemetry.latency_ms >= 0
    assert telemetry.usage is None
    assert telemetry.cost is None
    assert telemetry.model_name is None
    assert telemetry.request_id == "req-123"
    assert json.loads(seen[0].content) == {"question": "What is Python?"}


def test_partial_batch_isolates_connection_errors() -> None:
    """A connection failure stays an HTTP error and does not stop the batch."""

    def handle(request: httpx.Request) -> httpx.Response:
        question = json.loads(request.content)["question"]
        if question == "offline":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json={"answer": f"Answer for {question}"})

    result = collect_outputs(
        [_prompt("first", None), _prompt("offline", None), _prompt("third", None)],
        _settings(),
        _client(handle),
    )

    assert [item.case.input for item in result.captured] == ["first", "third"]
    assert len(result.errors) == 1
    assert result.errors[0].index == 1
    assert result.errors[0].input == "offline"
    assert result.errors[0].message == "The AI application could not be reached."
    assert "passed" not in result.errors[0].message
    assert "failed" not in result.errors[0].message


def test_timeout_invalid_json_and_http_error_stay_isolated() -> None:
    """Transport and response failures do not become evaluation cases."""

    failures: list[tuple[Exception | None, httpx.Response | None, str]] = [
        (httpx.ReadTimeout("slow"), None, "did not respond before the timeout"),
        (None, httpx.Response(500, json={"detail": "secret-body"}), "unsuccessful"),
        (None, httpx.Response(200, text="not-json"), "could not be read"),
        (None, httpx.Response(200, json=["answer"]), "could not be read"),
        (None, httpx.Response(200, json={"other": "value"}), "answer field"),
        (None, httpx.Response(200, json={"answer": "  "}), "text answer"),
    ]
    for raised, response, snippet in failures:
        result = collect_outputs(
            [_prompt("What is Python?", None)],
            _settings(),
            _client(_failure_handler(raised, response)),
        )
        assert result.captured == []
        assert snippet in result.errors[0].message
        assert "secret-body" not in result.errors[0].message


def test_custom_fields_bearer_token_and_no_secret_echo() -> None:
    """The connector sends the configured field and bearer token."""

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer secret-token"
        assert "x-ai-eval-key" not in request.headers
        assert json.loads(request.content) == {"prompt": "Hello"}
        return httpx.Response(200, json={"completion": "Hi"})

    result = collect_outputs(
        [_prompt("Hello", None)],
        _settings(
            request_field="prompt",
            response_field="completion",
            bearer_token="secret-token",
        ),
        _client(handle),
    )

    assert result.errors == []
    assert result.captured[0].case.actual_output == "Hi"
    dumped = result.model_dump_json()
    assert "secret-token" not in dumped


def test_collect_request_rejects_target_url_and_oversized_batches() -> None:
    """Callers cannot choose a target URL or send more than ten prompts."""

    with pytest.raises(ValidationError):
        HttpCollectRequest.model_validate(
            {
                "target_url": "http://169.254.169.254/latest",
                "prompts": [{"input": "What is Python?"}],
            }
        )
    HttpCollectRequest(
        prompts=[_prompt(f"Prompt {index}", None) for index in range(MAX_HTTP_PROMPTS)]
    )
    with pytest.raises(ValidationError):
        HttpCollectRequest(
            prompts=[
                _prompt(f"Prompt {index}", None)
                for index in range(MAX_HTTP_PROMPTS + 1)
            ]
        )


def test_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only an absolute http(s) URL configured by the operator is accepted."""

    monkeypatch.setenv("AI_EVAL_TARGET_URL", "https://approved.example/ask")
    monkeypatch.setenv("AI_EVAL_REQUEST_FIELD", "prompt")
    monkeypatch.setenv("AI_EVAL_RESPONSE_FIELD", "")
    monkeypatch.setenv("AI_EVAL_TARGET_BEARER_TOKEN", "secret-token")
    monkeypatch.setenv("AI_EVAL_TARGET_TIMEOUT_SECONDS", "9")
    monkeypatch.setenv("AI_EVAL_ACCESS_KEY", "")

    settings = HttpConnectorSettings.from_env()

    assert settings.target_url == "https://approved.example/ask"
    assert settings.request_field == "prompt"
    assert settings.response_field == "answer"
    assert settings.timeout_seconds == 9
    assert settings.bearer_token is not None
    assert settings.bearer_token.get_secret_value() == "secret-token"
    assert settings.access_key is None


def test_invalid_environment_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing and non-HTTP targets fail before any request is sent."""

    monkeypatch.delenv("AI_EVAL_TARGET_URL", raising=False)
    with pytest.raises(ConnectorConfigError, match="AI_EVAL_TARGET_URL"):
        HttpConnectorSettings.from_env()

    monkeypatch.setenv("AI_EVAL_TARGET_URL", "file:///etc/passwd")
    with pytest.raises(ConnectorConfigError, match="target_url"):
        HttpConnectorSettings.from_env()
    assert "passwd" not in _config_error()

    monkeypatch.setenv("AI_EVAL_TARGET_URL", TARGET_URL)
    monkeypatch.setenv("AI_EVAL_TARGET_TIMEOUT_SECONDS", "later")
    with pytest.raises(ConnectorConfigError, match="positive number"):
        HttpConnectorSettings.from_env()


def test_runner_receives_captured_cases_and_telemetry() -> None:
    """Collected outputs can be judged later without mixing in HTTP errors."""

    result = collect_outputs(
        [
            _prompt("What is Python?"),
            _prompt("What is quantum computing?", None),
        ],
        _settings(),
        _client(_json_handler("Python is a programming language.")),
    )
    cases = [item.case for item in result.captured]
    records = run_evaluations(cases, [evaluate_exact_match])
    attach_application_telemetry(records, result.captured)

    assert records[0].results[0].status.value == "passed"
    assert records[1].results[0].status.value == "skipped"
    assert records[0].application_telemetry is not None
    assert records[0].application_telemetry.source == "http_api"
    assert records[0].application_telemetry.cost is None
    attach_application_telemetry(records, [])
    assert records[0].application_telemetry.source == "http_api"


def test_collect_route_returns_captured_output() -> None:
    """The route collects through the injected client and configured settings."""

    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == TARGET_URL
        return httpx.Response(
            200,
            json={"answer": "Python is a programming language."},
        )

    response = _route_client(_settings(), _client(handle)).post(
        "/api/v2/connectors/http/collect",
        json={
            "prompts": [
                {
                    "input": "What is Python?",
                    "expected_output": "Python is a programming language.",
                },
                {"input": "What is quantum computing?"},
            ]
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["captured"]) == 2
    assert payload["errors"] == []
    restored = CapturedApplicationOutput.model_validate(payload["captured"][0])
    assert restored.case.actual_output == "Python is a programming language."
    assert restored.application_telemetry.usage is None
    assert restored.application_telemetry.cost is None


def test_collect_route_keeps_a_failed_prompt_out_of_captured() -> None:
    """One failed HTTP call is reported separately from captured answers."""

    def handle(request: httpx.Request) -> httpx.Response:
        question = json.loads(request.content)["question"]
        if question == "What is quantum computing?":
            raise httpx.ConnectError("down")
        return httpx.Response(200, json={"answer": "Python is a programming language."})

    response = _route_client(_settings(), _client(handle)).post(
        "/api/v2/connectors/http/collect",
        json={
            "prompts": [
                {"input": "What is Python?"},
                {"input": "What is quantum computing?"},
            ]
        },
    )

    payload = response.json()
    assert response.status_code == 200
    assert len(payload["captured"]) == 1
    assert payload["errors"][0]["index"] == 1
    assert payload["errors"][0]["message"] == (
        "The AI application could not be reached."
    )


def test_route_access_key_and_missing_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The route stays closed when its key or target URL is not configured."""

    monkeypatch.delenv("AI_EVAL_TARGET_URL", raising=False)
    missing = TestClient(app).post(
        "/api/v2/connectors/http/collect",
        json={"prompts": [{"input": "What is Python?"}]},
    )
    assert missing.status_code == 503
    assert "AI_EVAL_TARGET_URL" in missing.json()["detail"]
    assert "passwd" not in missing.json()["detail"]

    protected = _route_client(
        _settings(access_key=SecretStr("local-key")),
        _client(_json_handler("Python is a programming language.")),
    )
    denied = protected.post(
        "/api/v2/connectors/http/collect",
        json={"prompts": [{"input": "What is Python?"}]},
        headers={"X-AI-Eval-Key": "wrong-key"},
    )
    allowed = protected.post(
        "/api/v2/connectors/http/collect",
        json={"prompts": [{"input": "What is Python?"}]},
        headers={"X-AI-Eval-Key": "local-key"},
    )

    assert denied.status_code == 401
    assert "local-key" not in denied.text
    assert "wrong-key" not in denied.text
    assert allowed.status_code == 200


def test_openapi_schema_does_not_accept_a_target_url() -> None:
    """The public contract exposes prompts, not an outbound URL."""

    schema = app.openapi()["components"]["schemas"]["HttpCollectRequest"]

    assert set(schema["properties"]) == {"prompts"}
    assert schema["additionalProperties"] is False


def test_demo_application_answers_without_a_model() -> None:
    """The local demo API returns a flat answer for a question."""

    response = TestClient(demo_app).post(
        "/ask",
        json={"question": "What is Python?"},
    )

    assert response.status_code == 200
    assert response.json() == {"answer": "Python is a programming language."}


def test_prompt_lines_pair_expected_answers() -> None:
    """The panel pairs each prompt line with the expected answer on that line."""

    prompts = prompts_from_lines(
        "What is Python?\n\nWhat is quantum computing?\n",
        "Python is a programming language.\n",
    )

    assert [prompt.input for prompt in prompts] == [
        "What is Python?",
        "What is quantum computing?",
    ]
    assert prompts[0].expected_output == "Python is a programming language."
    assert prompts[1].expected_output is None


def _failure_handler(
    raised: Exception | None,
    response: httpx.Response | None,
) -> Handler:
    """Return a handler that raises or responds with a prepared failure."""

    def handle(_request: httpx.Request) -> httpx.Response:
        if raised is not None:
            raise raised
        if response is None:
            raise AssertionError("A failure response is required.")
        return response

    return handle


def _route_client(
    settings: HttpConnectorSettings,
    client: httpx.Client,
) -> TestClient:
    """Return a test client with the outbound call and settings injected."""

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_http_client] = lambda: client
    return TestClient(app)


def _config_error() -> str:
    """Return the safe configuration error for the current environment."""

    try:
        HttpConnectorSettings.from_env()
    except ConnectorConfigError as exc:
        return exc.message
    raise AssertionError("Expected the connector configuration to be rejected.")


@pytest.fixture(autouse=True)
def _clear_overrides() -> object:
    """Keep route overrides from leaking between tests."""

    app.dependency_overrides.clear()
    yield
    app.dependency_overrides.clear()


def test_case_round_trip_matches_the_documented_shape() -> None:
    """Captured JSON can be loaded back into the existing evaluation models."""

    captured = collect_outputs(
        [_prompt()],
        _settings(),
        _client(_json_handler("Python is a programming language.", "req-123")),
    ).model_dump()
    item = captured["captured"][0]

    case = EvaluationCase.model_validate(item["case"])
    telemetry = CapturedApplicationOutput.model_validate(item).application_telemetry

    assert case.input == "What is Python?"
    assert telemetry.request_id == "req-123"
    assert telemetry.usage is None
    assert telemetry.cost is None
