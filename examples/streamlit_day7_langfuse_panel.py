"""Optional Streamlit panel: preview and import Langfuse traces.

The panel calls AI Eval's own backend, never Langfuse, so Langfuse keys stay
on the server. It does not evaluate anything; imported cases go through the
host app's metric picker and runner after you review them.
"""

import os
from datetime import UTC, date, datetime, time, timedelta

import httpx
import streamlit as st

from ai_eval.adapters.http_adapter import CapturedApplicationOutput
from ai_eval.adapters.langfuse_models import (
    MAX_WINDOW,
    ImportResponse,
    PreviewItem,
    PreviewResponse,
    ToolCall,
)
from ai_eval.evaluators.tool_selection import evidence_key

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
PREVIEW_PATH = "/api/v2/connectors/langfuse/preview"
IMPORT_PATH = "/api/v2/connectors/langfuse/import"
IMPORTED_CASES_KEY = "langfuse_imported_cases"
_PREVIEW_KEY = "langfuse_preview"
_CURSOR_KEY = "langfuse_next_cursor"
_IMPORT_KEY = "langfuse_import"
_ERROR_KEY = "langfuse_error"
_TIMEOUT_SECONDS = 120


class LangfusePanelError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def render_langfuse_panel(
    backend_url: str | None = None,
    access_key: str | None = None,
) -> list[CapturedApplicationOutput]:
    """Preview roots, import the selected ones, and return them as captures."""

    backend = (backend_url or os.environ.get("AI_EVAL_BACKEND_URL") or DEFAULT_BACKEND_URL)
    key = access_key if access_key is not None else os.environ.get("AI_EVAL_ACCESS_KEY", "")
    window = _window_inputs()
    if st.button("Preview traces", key="langfuse_preview_button", disabled=window is None):
        _preview(backend, key, window, cursor=None)
    _show_error()
    previews: list[PreviewItem] = st.session_state.get(_PREVIEW_KEY, [])
    if not previews:
        st.caption("Preview completed root traces, then pick the ones to import.")
        return _captured()
    selected = st.multiselect(
        "Traces to import",
        options=[item.root_observation_id for item in previews],
        format_func=lambda root_id: _label(previews, root_id),
        key="langfuse_selected_roots",
    )
    load_more, do_import = st.columns(2)
    if load_more.button(
        "Load more",
        key="langfuse_more",
        disabled=not st.session_state.get(_CURSOR_KEY) or window is None,
        width="stretch",
    ):
        _preview(backend, key, window, cursor=st.session_state.get(_CURSOR_KEY))
        st.rerun()
    if do_import.button(
        f"Import {len(selected)} trace(s)",
        key="langfuse_import_button",
        type="primary",
        disabled=not selected or window is None,
        width="stretch",
    ):
        _import(backend, key, window, selected)
    _show_import()
    return _captured()


def _window_inputs() -> tuple[datetime, datetime] | None:
    """Pick a start-time window of at most 31 days, in UTC."""

    today = datetime.now(UTC).date()
    left, right = st.columns(2)
    start: date = left.date_input("From (UTC)", value=today - timedelta(days=1), key="langfuse_from")
    end: date = right.date_input("To (UTC, inclusive)", value=today, key="langfuse_to")
    begin = datetime.combine(start, time.min, tzinfo=UTC)
    finish = datetime.combine(end + timedelta(days=1), time.min, tzinfo=UTC)
    if finish <= begin or finish - begin > MAX_WINDOW:
        st.caption("Choose a window of 1 to 31 days.")
        return None
    return begin, finish


def _preview(
    backend: str,
    key: str,
    window: tuple[datetime, datetime] | None,
    cursor: str | None,
) -> None:
    """Fetch one page of previews; append when following a cursor."""

    if window is None:
        return
    body: dict[str, object] = {**_window_body(window), "limit": 20}
    if cursor:
        body["cursor"] = cursor
    try:
        page = PreviewResponse.model_validate(_post(backend, PREVIEW_PATH, key, body))
    except LangfusePanelError as exc:
        st.session_state[_ERROR_KEY] = exc.message
        return
    existing = st.session_state.get(_PREVIEW_KEY, []) if cursor else []
    known = {item.root_observation_id for item in existing}
    st.session_state[_PREVIEW_KEY] = existing + [
        item for item in page.items if item.root_observation_id not in known
    ]
    st.session_state[_CURSOR_KEY] = page.next_cursor
    st.session_state[_ERROR_KEY] = None


def _import(
    backend: str,
    key: str,
    window: tuple[datetime, datetime] | None,
    selected: list[str],
) -> None:
    """Import the selected roots. Nothing is evaluated here."""

    if window is None:
        return
    body = {**_window_body(window), "root_observation_ids": selected}
    try:
        result = ImportResponse.model_validate(_post(backend, IMPORT_PATH, key, body))
    except LangfusePanelError as exc:
        st.session_state[_ERROR_KEY] = exc.message
        return
    st.session_state[_IMPORT_KEY] = result
    st.session_state[IMPORTED_CASES_KEY] = [
        item.case.model_dump(mode="json") for item in result.imported
    ]
    st.session_state[_ERROR_KEY] = None


def _show_import() -> None:
    """Show each imported case, its tools, and its warnings."""

    result: ImportResponse | None = st.session_state.get(_IMPORT_KEY)
    if result is None:
        return
    for failure in result.errors:
        st.warning(f"{failure.root_observation_id}: {failure.message}")
    if not result.imported:
        return
    st.caption(
        f"Imported {len(result.imported)} case(s). Review the text before "
        "running LLM judges: traces can contain personal data."
    )
    for item in result.imported:
        tools = ", ".join(call.name or "(unnamed)" for call in item.tool_calls) or "none"
        with st.expander(f"{item.case.input[:80]} · tools: {tools}"):
            st.caption(f"Answer: {item.case.actual_output}")
            for warning in item.warnings:
                st.caption(f"• {warning}")


def imported_tool_evidence() -> dict[tuple[str, str], list[ToolCall]]:
    """Tool calls of the imported traces, keyed like tool_selection expects."""

    result: ImportResponse | None = st.session_state.get(_IMPORT_KEY)
    if result is None:
        return {}
    return {
        evidence_key(item.case): list(item.tool_calls)
        for item in result.imported
    }


def _captured() -> list[CapturedApplicationOutput]:
    """Imported cases with their telemetry, in the connector's shape."""

    result: ImportResponse | None = st.session_state.get(_IMPORT_KEY)
    if result is None:
        return []
    return [
        CapturedApplicationOutput(
            case=item.case,
            application_telemetry=item.application_telemetry,
        )
        for item in result.imported
    ]


def _post(backend: str, path: str, key: str, body: dict[str, object]) -> object:
    """Call the AI Eval backend and translate failures into safe messages."""

    headers = {"X-AI-Eval-Key": key.strip()} if key.strip() else {}
    try:
        response = httpx.post(
            backend.rstrip("/") + path,
            json=body,
            headers=headers,
            timeout=_TIMEOUT_SECONDS,
        )
    except httpx.HTTPError as exc:
        raise LangfusePanelError("AI Eval's backend could not be reached.") from exc
    if response.status_code == 401:
        raise LangfusePanelError("The backend requires a valid AI_EVAL_ACCESS_KEY.")
    if response.status_code >= 400:
        detail = _detail(response)
        raise LangfusePanelError(detail or "The Langfuse import request failed.")
    try:
        return response.json()
    except ValueError as exc:
        raise LangfusePanelError("The backend returned an unreadable response.") from exc


def _detail(response: httpx.Response) -> str | None:
    """Show the backend's safe error message, if it sent one."""

    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        return None
    return detail if isinstance(detail, str) else None


def _window_body(window: tuple[datetime, datetime]) -> dict[str, str]:
    return {
        "from_start_time": window[0].isoformat(),
        "to_start_time": window[1].isoformat(),
    }


def _label(previews: list[PreviewItem], root_id: str) -> str:
    for item in previews:
        if item.root_observation_id == root_id:
            snippet = item.input_snippet or "(no input)"
            return f"{(item.start_time or '')[:16]} · {item.name or 'root'} · {snippet[:70]}"
    return root_id


def _show_error() -> None:
    message = st.session_state.get(_ERROR_KEY)
    if message:
        st.error(message)
