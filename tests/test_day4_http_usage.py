"""Offline tests for token usage captured by the HTTP connector."""

import asyncio
import json
from collections.abc import Callable

import httpx

from ai_eval.adapters.concurrent_http import collect_outputs_concurrent
from ai_eval.adapters.http_adapter import collect_outputs
from tests.test_http_connector import _client, _prompt, _settings

Handler = Callable[[httpx.Request], httpx.Response]


def test_http_connector_stores_provider_usage_when_present() -> None:
    """A response usage object is stored without estimating a total."""

    result = collect_outputs(
        [_prompt()],
        _settings(),
        _client(_handler({"input_tokens": 120, "output_tokens": 40})),
    )

    usage = result.captured[0].application_telemetry.usage
    assert usage is not None
    assert usage.input_tokens == 120
    assert usage.output_tokens == 40
    assert usage.total_tokens is None
    assert result.captured[0].application_telemetry.cost is None


def test_http_connector_accepts_prompt_style_usage() -> None:
    """Prompt and completion counts use the same token record."""

    usage_body = {
        "prompt_tokens": 12,
        "completion_tokens": 8,
        "total_tokens": 20,
    }
    result = collect_outputs(
        [_prompt()],
        _settings(),
        _client(_handler(usage_body, field_name="token_usage")),
    )

    usage = result.captured[0].application_telemetry.usage
    assert usage is not None
    assert usage.input_tokens == 12
    assert usage.output_tokens == 8
    assert usage.total_tokens == 20


def test_http_connector_leaves_usage_unknown_when_metadata_is_absent() -> None:
    """Missing or invalid usage does not become a calculated count."""

    missing = collect_outputs(
        [_prompt()],
        _settings(),
        _client(_handler(None)),
    )
    invalid = collect_outputs(
        [_prompt()],
        _settings(),
        _client(_handler({"input_tokens": "120", "output_tokens": True})),
    )

    assert missing.captured[0].application_telemetry.usage is None
    assert invalid.captured[0].application_telemetry.usage is None
    assert missing.captured[0].case.actual_output == "Python is a language."


def test_concurrent_collection_preserves_usage_and_order() -> None:
    """Concurrent capture keeps each prompt's own usage metadata."""

    async def scenario() -> None:
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(_ordered_handler),
            follow_redirects=False,
        )
        result = await collect_outputs_concurrent(
            [_prompt("What is Python?"), _prompt("What is Rust?")],
            _settings(),
            client,
            max_concurrency=2,
        )
        await client.aclose()
        first = result.captured[0].application_telemetry.usage
        second = result.captured[1].application_telemetry.usage
        assert first is not None
        assert second is not None
        assert first.input_tokens == 10
        assert second.input_tokens == 30
        assert [item.case.input for item in result.captured] == [
            "What is Python?",
            "What is Rust?",
        ]

    asyncio.run(scenario())


def _handler(
    usage: dict[str, object] | None,
    field_name: str = "usage",
) -> Handler:
    """Return a fake application response with optional usage."""

    def handle(request: httpx.Request) -> httpx.Response:
        body: dict[str, object] = {"answer": "Python is a language."}
        if usage is not None:
            body[field_name] = usage
        assert json.loads(request.content)["question"]
        return httpx.Response(200, json=body)

    return handle


def _ordered_handler(request: httpx.Request) -> httpx.Response:
    """Return a token count that depends on the prompt."""

    question = json.loads(request.content)["question"]
    tokens = 10 if "Python" in question else 30
    return httpx.Response(
        200,
        json={
            "answer": f"Answer for {question}",
            "usage": {"input_tokens": tokens, "output_tokens": 1},
        },
    )
