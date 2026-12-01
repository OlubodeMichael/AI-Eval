"""FastAPI route that collects outputs from the approved AI application."""

import secrets
from collections.abc import Iterator
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException

from ai_eval.adapters.http_adapter import (
    ConnectorConfigError,
    HttpCollectRequest,
    HttpCollectResponse,
    HttpConnectorSettings,
    collect_outputs,
)

router = APIRouter(
    prefix="/api/v2/connectors/http",
    tags=["http-connector"],
)


def get_settings() -> HttpConnectorSettings:
    """Load operator settings or reject the request when they are invalid."""

    try:
        return HttpConnectorSettings.from_env()
    except ConnectorConfigError as exc:
        raise HTTPException(status_code=503, detail=exc.message) from exc


SettingsDep = Annotated[HttpConnectorSettings, Depends(get_settings)]


def get_http_client(settings: SettingsDep) -> Iterator[httpx.Client]:
    """Provide an outbound client that does not follow redirects."""

    timeout = httpx.Timeout(settings.timeout_seconds)
    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        yield client


ClientDep = Annotated[httpx.Client, Depends(get_http_client)]


def require_access_key(
    settings: SettingsDep,
    x_ai_eval_key: Annotated[str | None, Header()] = None,
) -> None:
    """Require the operator key when one is configured."""

    if settings.access_key is None:
        return
    expected = settings.access_key.get_secret_value()
    if x_ai_eval_key is None or not _keys_match(x_ai_eval_key, expected):
        raise HTTPException(
            status_code=401,
            detail="A valid X-AI-Eval-Key header is required.",
        )


AccessDep = Annotated[None, Depends(require_access_key)]


@router.post("/collect", response_model=HttpCollectResponse)
def collect_http_outputs(
    body: HttpCollectRequest,
    settings: SettingsDep,
    client: ClientDep,
    _: AccessDep,
) -> HttpCollectResponse:
    """Collect outputs, including provider and model identity when known.

    The configured AI_EVAL_TARGET_PROVIDER overrides a provider in the
    response. AI_EVAL_TARGET_MODEL is used only when the response does
    not name the model that produced the answer.
    """

    return collect_outputs(body.prompts, settings, client)


def _keys_match(provided: str, expected: str) -> bool:
    """Compare keys without leaking which characters matched."""

    provided_bytes = provided.encode()
    expected_bytes = expected.encode()
    if len(provided_bytes) != len(expected_bytes):
        return False
    return secrets.compare_digest(provided_bytes, expected_bytes)
