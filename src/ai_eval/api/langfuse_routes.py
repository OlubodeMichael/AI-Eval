"""Preview and import Langfuse traces. No judges are called here.

LANGFUSE_HOST and the Langfuse keys come from the server environment, never
from the request, so callers cannot choose an outbound destination. Traces
can contain user data, so AI_EVAL_ACCESS_KEY is always required, even
locally. No endpoint returns the configured credentials.
"""

from collections.abc import Iterator
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException

from ai_eval.adapters.langfuse_adapter import (
    LangfuseRequestError,
    import_roots,
    preview_roots,
)
from ai_eval.adapters.langfuse_models import (
    ImportRequest,
    ImportResponse,
    LangfuseConfigError,
    LangfuseSettings,
    PreviewRequest,
    PreviewResponse,
)
from ai_eval.api.http_routes import _keys_match

router = APIRouter(
    prefix="/api/v2/connectors/langfuse",
    tags=["langfuse-connector"],
)


def get_langfuse_settings() -> LangfuseSettings:
    """Load server settings or reject the request with a safe message."""

    try:
        return LangfuseSettings.from_env()
    except LangfuseConfigError as exc:
        raise HTTPException(status_code=503, detail=exc.message) from exc


LangfuseSettingsDep = Annotated[LangfuseSettings, Depends(get_langfuse_settings)]


def require_langfuse_access(
    settings: LangfuseSettingsDep,
    x_ai_eval_key: Annotated[str | None, Header()] = None,
) -> None:
    """Always require the AI Eval access key for trace data."""

    expected = settings.access_key.get_secret_value()
    if x_ai_eval_key is None or not _keys_match(x_ai_eval_key, expected):
        raise HTTPException(
            status_code=401,
            detail="A valid X-AI-Eval-Key header is required.",
        )


LangfuseAccessDep = Annotated[None, Depends(require_langfuse_access)]


def get_langfuse_client(settings: LangfuseSettingsDep) -> Iterator[httpx.Client]:
    """A client bound to the configured host that never follows redirects."""

    with httpx.Client(
        base_url=settings.host,
        auth=(settings.public_key, settings.secret_key.get_secret_value()),
        timeout=httpx.Timeout(settings.timeout_seconds),
        follow_redirects=False,
        headers={"Accept": "application/json"},
    ) as client:
        yield client


LangfuseClientDep = Annotated[httpx.Client, Depends(get_langfuse_client)]


@router.post("/preview", response_model=PreviewResponse)
def preview_langfuse_roots(
    body: PreviewRequest,
    _: LangfuseAccessDep,
    client: LangfuseClientDep,
) -> PreviewResponse:
    """List completed root observations with masked, truncated snippets."""

    try:
        return preview_roots(client, body)
    except LangfuseRequestError as exc:
        raise HTTPException(status_code=_status(exc), detail=exc.message) from exc


@router.post("/import", response_model=ImportResponse)
def import_langfuse_roots(
    body: ImportRequest,
    _: LangfuseAccessDep,
    client: LangfuseClientDep,
) -> ImportResponse:
    """Rebuild the selected roots into evaluation cases. Nothing is judged."""

    try:
        return import_roots(client, body)
    except LangfuseRequestError as exc:
        raise HTTPException(status_code=_status(exc), detail=exc.message) from exc


def _status(exc: LangfuseRequestError) -> int:
    """Report upstream credential problems as a gateway error, not a 401."""

    if exc.status_code in {401, 403}:
        return 502
    return exc.status_code
