"""Offline tests for provider and model capture on HTTP responses."""

from collections.abc import Callable

import httpx

from ai_eval.adapters.http_adapter import HttpConnectorSettings, collect_outputs
from tests.test_http_connector import _client, _prompt, _settings

Handler = Callable[[httpx.Request], httpx.Response]


def test_response_provider_and_model_are_stored_with_usage() -> None:
    """A response can name the provider and model beside its token usage."""

    result = collect_outputs(
        [_prompt()],
        _settings(),
        _client(_handler(provider="response-provider", model="response-model")),
    )

    telemetry = result.captured[0].application_telemetry
    assert telemetry.provider == "response-provider"
    assert telemetry.model_name == "response-model"
    assert telemetry.usage is not None
    assert telemetry.usage.input_tokens == 12
    assert telemetry.cost is None


def test_configured_provider_overrides_the_response_provider() -> None:
    """Operator provider identity wins, while the response model still wins."""

    settings = _settings(provider="configured-provider", model_name="configured-model")
    result = collect_outputs(
        [_prompt()],
        settings,
        _client(_handler(provider="response-provider", model="response-model")),
    )

    telemetry = result.captured[0].application_telemetry
    assert telemetry.provider == "configured-provider"
    assert telemetry.model_name == "response-model"


def test_configured_model_is_used_when_the_response_omits_one() -> None:
    """The server model is only a fallback for a response that names none."""

    settings = HttpConnectorSettings(
        target_url="http://127.0.0.1:8001/ask",
        provider="configured-provider",
        model_name="configured-model",
    )
    result = collect_outputs(
        [_prompt()],
        settings,
        _client(_handler(provider=None, model=None)),
    )

    telemetry = result.captured[0].application_telemetry
    assert telemetry.provider == "configured-provider"
    assert telemetry.model_name == "configured-model"


def test_unreliable_identity_fields_stay_unknown() -> None:
    """Numbers and blank names are not treated as a provider or model."""

    result = collect_outputs(
        [_prompt()],
        _settings(),
        _client(_handler(provider=None, model=None, raw_provider=12, raw_model="  ")),
    )

    telemetry = result.captured[0].application_telemetry
    assert telemetry.provider is None
    assert telemetry.model_name is None


def _handler(
    provider: str | None,
    model: str | None,
    raw_provider: object | None = None,
    raw_model: object | None = None,
) -> Handler:
    """Return a fake application response with optional identity fields."""

    def handle(request: httpx.Request) -> httpx.Response:
        del request
        body: dict[str, object] = {
            "answer": "Python is a language.",
            "usage": {"input_tokens": 12, "output_tokens": 3},
        }
        if raw_provider is not None:
            body["provider"] = raw_provider
        elif provider is not None:
            body["provider"] = provider
        if raw_model is not None:
            body["model"] = raw_model
        elif model is not None:
            body["model"] = model
        return httpx.Response(200, json=body)

    return handle
