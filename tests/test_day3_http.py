"""Offline tests for bounded concurrent HTTP collection."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ai_eval.adapters.concurrent_http import collect_outputs_concurrent
from ai_eval.adapters.http_adapter import HttpConnectorSettings, HttpPrompt
from ai_eval.api.concurrent_routes import (
    ConcurrentCollectRequest,
    get_async_http_client,
)
from ai_eval.api.http_routes import get_settings
from ai_eval.api.main import app

TARGET_URL = "http://127.0.0.1:8001/ask"


class DelayTransport(httpx.AsyncBaseTransport):
    """Async transport that overlaps requests and records the peak."""

    def __init__(self) -> None:
        self.current = 0
        self.peak = 0
        self._lock = asyncio.Lock()

    async def handle_async_request(
        self,
        request: httpx.Request,
    ) -> httpx.Response:
        question = json.loads(request.content)["question"]
        await self._enter()
        try:
            if question == "fail":
                return httpx.Response(500, json={"detail": "secret-body"})
            delay = 0.08 if question == "slow" else 0.01
            await asyncio.sleep(delay)
            return httpx.Response(
                200,
                json={"answer": f"Answer {question}"},
            )
        finally:
            await self._leave()

    async def _enter(self) -> None:
        async with self._lock:
            self.current += 1
            self.peak = max(self.peak, self.current)

    async def _leave(self) -> None:
        async with self._lock:
            self.current -= 1


def _settings() -> HttpConnectorSettings:
    return HttpConnectorSettings(
        target_url=TARGET_URL,
        request_field="question",
        response_field="answer",
        timeout_seconds=20,
    )


def _prompts(*texts: str) -> list[HttpPrompt]:
    return [HttpPrompt(input=text) for text in texts]


def test_concurrent_collection_preserves_order_and_bounds() -> None:
    """Slow requests finish later without reordering or exceeding the cap."""

    transport = DelayTransport()
    client = httpx.AsyncClient(transport=transport)

    async def run() -> None:
        result = await collect_outputs_concurrent(
            _prompts("slow", "fast", "also-fast", "last"),
            _settings(),
            client,
            max_concurrency=2,
        )
        assert [item.case.input for item in result.captured] == [
            "slow",
            "fast",
            "also-fast",
            "last",
        ]
        assert [item.case.actual_output for item in result.captured] == [
            "Answer slow",
            "Answer fast",
            "Answer also-fast",
            "Answer last",
        ]
        assert result.errors == []
        assert transport.peak == 2
        for item in result.captured:
            assert item.application_telemetry.source == "http_api"
            assert item.application_telemetry.latency_ms is not None
            assert item.application_telemetry.usage is None
            assert item.application_telemetry.cost is None

    asyncio.run(run())


def test_concurrent_collection_isolates_failed_prompts() -> None:
    """One HTTP failure keeps its original index and does not stop the batch."""

    transport = DelayTransport()
    client = httpx.AsyncClient(transport=transport)

    async def run() -> None:
        result = await collect_outputs_concurrent(
            _prompts("first", "fail", "third"),
            _settings(),
            client,
            max_concurrency=3,
        )
        assert [item.case.input for item in result.captured] == [
            "first",
            "third",
        ]
        assert len(result.errors) == 1
        assert result.errors[0].index == 1
        assert result.errors[0].input == "fail"
        assert "secret-body" not in result.errors[0].message
        assert "passed" not in result.errors[0].message

    asyncio.run(run())


def test_concurrency_outside_range_is_rejected() -> None:
    """The collector refuses fewer than one or more than four requests."""

    client = httpx.AsyncClient(transport=DelayTransport())

    async def run() -> None:
        with pytest.raises(ValueError, match="between 1 and 4"):
            await collect_outputs_concurrent(
                _prompts("one"),
                _settings(),
                client,
                max_concurrency=5,
            )

    asyncio.run(run())


def test_concurrent_route_rejects_a_caller_supplied_target() -> None:
    """The public body cannot choose an outbound URL."""

    with pytest.raises(ValidationError):
        ConcurrentCollectRequest.model_validate(
            {
                "target_url": "http://169.254.169.254/latest",
                "prompts": [{"input": "What is Python?"}],
                "max_concurrency": 2,
            }
        )


def test_concurrent_route_returns_inputs_in_order() -> None:
    """The new route collects through the injected async client."""

    def handle(request: httpx.Request) -> httpx.Response:
        question = json.loads(request.content)["question"]
        return httpx.Response(200, json={"answer": f"Answer {question}"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    app.dependency_overrides[get_settings] = _settings
    app.dependency_overrides[get_async_http_client] = lambda: client
    try:
        response = TestClient(app).post(
            "/api/v2/connectors/http/collect-concurrent",
            json={
                "prompts": [
                    {"input": "What is Python?"},
                    {"input": "What is Rust?"},
                ],
                "max_concurrency": 2,
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert payload["errors"] == []
    assert [item["case"]["input"] for item in payload["captured"]] == [
        "What is Python?",
        "What is Rust?",
    ]
    assert payload["captured"][0]["application_telemetry"]["cost"] is None


def test_original_collect_route_remains_registered() -> None:
    """Day 2 collection stays available beside the concurrent route."""

    paths = app.openapi()["paths"]

    assert "/api/v2/connectors/http/collect" in paths
    assert "/api/v2/connectors/http/collect-concurrent" in paths
