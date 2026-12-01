"""Concurrent collection route. The original /collect route is unchanged."""

from collections.abc import AsyncIterator
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field

from ai_eval.adapters.concurrent_http import (
    MAX_HTTP_CONCURRENCY,
    MIN_HTTP_CONCURRENCY,
    collect_outputs_concurrent,
)
from ai_eval.adapters.http_adapter import (
    MAX_HTTP_PROMPTS,
    HttpCollectResponse,
    HttpPrompt,
)
from ai_eval.api.http_routes import AccessDep, SettingsDep

router = APIRouter(
    prefix="/api/v2/connectors/http",
    tags=["http-connector"],
)


class ConcurrentCollectRequest(BaseModel):
    """A bounded concurrent batch. The target URL is not accepted here."""

    model_config = ConfigDict(extra="forbid")

    prompts: list[HttpPrompt] = Field(
        min_length=1,
        max_length=MAX_HTTP_PROMPTS,
    )
    max_concurrency: int = Field(
        default=MIN_HTTP_CONCURRENCY,
        ge=MIN_HTTP_CONCURRENCY,
        le=MAX_HTTP_CONCURRENCY,
    )


async def get_async_http_client(
    settings: SettingsDep,
) -> AsyncIterator[httpx.AsyncClient]:
    """Provide one async client that does not follow redirects."""

    timeout = httpx.Timeout(settings.timeout_seconds)
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=False,
    ) as client:
        yield client


AsyncClientDep = Annotated[httpx.AsyncClient, Depends(get_async_http_client)]


@router.post(
    "/collect-concurrent",
    response_model=HttpCollectResponse,
)
async def collect_http_outputs_concurrent(
    body: ConcurrentCollectRequest,
    settings: SettingsDep,
    client: AsyncClientDep,
    _: AccessDep,
) -> HttpCollectResponse:
    """Collect application outputs with bounded concurrency."""

    return await collect_outputs_concurrent(
        body.prompts,
        settings,
        client,
        body.max_concurrency,
    )
