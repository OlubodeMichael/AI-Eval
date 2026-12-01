"""Optional panel that collects outputs from AI Eval's HTTP connector.

Collection stays separate from judging. Callers pass the captured cases to
the existing evaluation runner, then attach application telemetry.
"""

import os
from collections.abc import Sequence

import httpx
import streamlit as st
from pydantic import ValidationError

from ai_eval.adapters.http_adapter import (
    MAX_HTTP_PROMPTS,
    CapturedApplicationOutput,
    HttpCollectResponse,
    HttpPrompt,
    attach_application_telemetry,
)
from ai_eval.runner.models import CaseEvaluation

DEFAULT_COLLECT_URL = (
    "http://127.0.0.1:8000/api/v2/connectors/http/collect"
)
COLLECT_TIMEOUT_SECONDS = 230
HTTP_CAPTURED_KEY = "http_captured"
_ERROR_KEY = "http_collect_errors"
_UNREACHABLE = "AI Eval's HTTP connector could not be reached."
_REJECTED = "AI Eval's HTTP connector rejected the request."
_UNREADABLE = "AI Eval's HTTP connector returned an unreadable response."
_UNAUTHORIZED = "The HTTP connector requires a valid access key."


class HttpPanelError(Exception):
    """Raised when the panel cannot read a connector response."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def render_http_panel(
    access_key: str | None = None,
    backend_url: str | None = None,
) -> list[CapturedApplicationOutput]:
    """Collect prompts from AI Eval's backend and return captured outputs."""

    prompts_text = st.text_area(
        "Prompts",
        placeholder="One prompt per line",
        height=120,
    )
    expected_text = st.text_area(
        "Expected outputs · optional",
        placeholder="One expected output per line, aligned with the prompts",
        height=80,
    )
    if st.button("Collect responses", key="collect_http_responses"):
        _store_collection(prompts_text, expected_text, access_key, backend_url)
    _show_errors()
    captured = _stored_captured()
    if captured:
        st.caption(f"Captured {len(captured)} application responses.")
    return captured


def prompts_from_lines(prompt_text: str, expected_text: str) -> list[HttpPrompt]:
    """Pair non-empty prompt lines with optional expected answers."""

    prompts = [line.strip() for line in prompt_text.splitlines() if line.strip()]
    expected = [line.strip() for line in expected_text.splitlines()]
    return [
        HttpPrompt(
            input=prompt,
            expected_output=expected[index] if index < len(expected) else None,
        )
        for index, prompt in enumerate(prompts)
    ]


def _store_collection(
    prompt_text: str,
    expected_text: str,
    access_key: str | None,
    backend_url: str | None,
) -> None:
    """Replace the stored collection with the latest connector result."""

    try:
        prompts = prompts_from_lines(prompt_text, expected_text)
        _require_batch(prompts)
        response = _post_prompts(prompts, access_key, backend_url)
    except HttpPanelError as exc:
        _store_failure(exc.message)
        return
    except ValidationError:
        _store_failure("Enter a prompt before collecting responses.")
        return
    st.session_state[HTTP_CAPTURED_KEY] = response.captured
    st.session_state[_ERROR_KEY] = [item.message for item in response.errors]


def _store_failure(message: str) -> None:
    """Clear captured outputs and show one safe panel error."""

    st.session_state[HTTP_CAPTURED_KEY] = []
    st.session_state[_ERROR_KEY] = [message]


def _post_prompts(
    prompts: Sequence[HttpPrompt],
    access_key: str | None,
    backend_url: str | None,
) -> HttpCollectResponse:
    """Call the connector and validate its response."""

    try:
        response = httpx.post(
            _collect_url(backend_url),
            json={"prompts": [prompt.model_dump() for prompt in prompts]},
            headers=_panel_headers(access_key),
            timeout=COLLECT_TIMEOUT_SECONDS,
        )
    except httpx.HTTPError as exc:
        raise HttpPanelError(_UNREACHABLE) from exc
    if response.status_code == 401:
        raise HttpPanelError(_UNAUTHORIZED)
    if response.status_code >= 400:
        raise HttpPanelError(_REJECTED)
    return _parse_response(response)


def _parse_response(response: httpx.Response) -> HttpCollectResponse:
    """Validate the connector payload without showing the raw body."""

    try:
        return HttpCollectResponse.model_validate(response.json())
    except (ValidationError, ValueError) as exc:
        raise HttpPanelError(_UNREADABLE) from exc


def _require_batch(prompts: Sequence[HttpPrompt]) -> None:
    """Keep the panel inside the connector's batch limit."""

    if not prompts:
        raise HttpPanelError("Enter at least one prompt.")
    if len(prompts) > MAX_HTTP_PROMPTS:
        raise HttpPanelError(
            f"Collect at most {MAX_HTTP_PROMPTS} prompts at a time."
        )


def _collect_url(backend_url: str | None) -> str:
    """Return the explicit backend URL or the local connector default."""

    if backend_url is not None and backend_url.strip():
        return backend_url.strip()
    configured = os.environ.get("AI_EVAL_COLLECT_URL", "").strip()
    if configured:
        return configured
    return DEFAULT_COLLECT_URL


def _panel_headers(access_key: str | None) -> dict[str, str]:
    """Send the backend key only when the caller supplied one."""

    if access_key is None or not access_key.strip():
        return {}
    return {"X-AI-Eval-Key": access_key.strip()}


def _show_errors() -> None:
    """Show isolated connector errors from the latest collection."""

    for message in st.session_state.get(_ERROR_KEY, []):
        st.warning(message)


def _stored_captured() -> list[CapturedApplicationOutput]:
    """Return captured outputs stored for this browser session."""

    stored = st.session_state.get(HTTP_CAPTURED_KEY, [])
    if not isinstance(stored, list):
        return []
    return [
        item
        for item in stored
        if isinstance(item, CapturedApplicationOutput)
    ]


def apply_stored_telemetry(records: Sequence[CaseEvaluation]) -> None:
    """Attach the latest captured telemetry to matching evaluation records."""

    attach_application_telemetry(records, _stored_captured())
