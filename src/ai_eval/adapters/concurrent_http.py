"""Collect application outputs with a bounded number of concurrent requests.

This wraps the Day 2 connector. The approved target still comes from
operator settings, and each prompt keeps its original index.
"""

import asyncio
import logging
import time
from collections.abc import Sequence

import httpx

from ai_eval.adapters.http_adapter import (
    CapturedApplicationOutput,
    ConnectorRequestError,
    HttpCollectError,
    HttpCollectResponse,
    HttpConnectorSettings,
    HttpPrompt,
    build_target_headers,
    capture_response,
    log_connector_failure,
)

logger = logging.getLogger(__name__)

MIN_HTTP_CONCURRENCY = 1
MAX_HTTP_CONCURRENCY = 4
_UNEXPECTED_MESSAGE = (
    "The AI application request could not be completed."
)


async def collect_outputs_concurrent(
    prompts: Sequence[HttpPrompt],
    settings: HttpConnectorSettings,
    client: httpx.AsyncClient,
    max_concurrency: int = 1,
) -> HttpCollectResponse:
    """Collect prompts concurrently and return them in input order."""

    _require_concurrency(max_concurrency)
    semaphore = asyncio.Semaphore(max_concurrency)
    outcomes = await asyncio.gather(
        *(
            _capture_indexed(index, prompt, settings, client, semaphore)
            for index, prompt in enumerate(prompts)
        )
    )
    return _response_in_order(outcomes)


def _require_concurrency(max_concurrency: int) -> None:
    """Reject a concurrency setting outside the supported range."""

    if not MIN_HTTP_CONCURRENCY <= max_concurrency <= MAX_HTTP_CONCURRENCY:
        raise ValueError("max_concurrency must be between 1 and 4.")


async def _capture_indexed(
    index: int,
    prompt: HttpPrompt,
    settings: HttpConnectorSettings,
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
) -> tuple[int, CapturedApplicationOutput | HttpCollectError]:
    """Capture one prompt after a concurrency slot is available."""

    async with semaphore:
        outcome = await _capture_safely(index, prompt, settings, client)
    return index, outcome


async def _capture_safely(
    index: int,
    prompt: HttpPrompt,
    settings: HttpConnectorSettings,
    client: httpx.AsyncClient,
) -> CapturedApplicationOutput | HttpCollectError:
    """Return an output or a safe error for one prompt."""

    try:
        return await _capture_output(prompt, settings, client)
    except ConnectorRequestError as exc:
        log_connector_failure(index, exc)
        return _error(index, prompt, exc.message)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "HTTP connector request %s failed (%s).",
            index,
            type(exc).__name__,
        )
        return _error(index, prompt, _UNEXPECTED_MESSAGE)


async def _capture_output(
    prompt: HttpPrompt,
    settings: HttpConnectorSettings,
    client: httpx.AsyncClient,
) -> CapturedApplicationOutput:
    """Time one request, excluding time spent waiting for a slot."""

    started = time.perf_counter()
    try:
        response = await client.post(
            settings.target_url,
            json={settings.request_field: prompt.input},
            headers=build_target_headers(settings),
            timeout=settings.timeout_seconds,
        )
    except httpx.TimeoutException as exc:
        raise ConnectorRequestError(
            "The AI application did not respond before the timeout."
        ) from exc
    except httpx.TransportError as exc:
        raise ConnectorRequestError(
            "The AI application could not be reached."
        ) from exc
    latency_ms = (time.perf_counter() - started) * 1000
    return capture_response(prompt, settings, response, latency_ms)


def _response_in_order(
    outcomes: Sequence[
        tuple[int, CapturedApplicationOutput | HttpCollectError]
    ],
) -> HttpCollectResponse:
    """Place successes and failures in their original prompt order."""

    ordered = sorted(outcomes, key=lambda item: item[0])
    captured: list[CapturedApplicationOutput] = []
    errors: list[HttpCollectError] = []
    for _index, outcome in ordered:
        if isinstance(outcome, CapturedApplicationOutput):
            captured.append(outcome)
            continue
        errors.append(outcome)
    return HttpCollectResponse(captured=captured, errors=errors)


def _error(index: int, prompt: HttpPrompt, message: str) -> HttpCollectError:
    """Build one isolated request error."""

    return HttpCollectError(
        index=index,
        input=prompt.input,
        message=message,
    )
