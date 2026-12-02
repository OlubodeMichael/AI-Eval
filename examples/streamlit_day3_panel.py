"""Optional concurrent collection and evaluation panel.

This does not replace the existing input panel. It stores captured outputs
and evaluation records in session state so the host app can save a run.
"""

import os
from collections.abc import Mapping, Sequence

import httpx
import streamlit as st

from ai_eval.adapters.http_adapter import (
    CapturedApplicationOutput,
    HttpCollectResponse,
    HttpPrompt,
)
from ai_eval.evaluators.models import EvaluationStatus
from ai_eval.runner.models import CaseEvaluation
from ai_eval.runner.parallel import (
    Evaluator,
    retry_errored_results,
    run_evaluations_concurrent,
)
from ai_eval.telemetry.latency import build_latency_report
from examples.streamlit_http_panel import prompts_from_lines

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
CONCURRENT_PATH = "/api/v2/connectors/http/collect-concurrent"
COLLECT_TIMEOUT_SECONDS = 230
DAY3_CAPTURED_KEY = "day3_captured"
DAY3_RECORDS_KEY = "day3_records"
DAY3_ERRORS_KEY = "day3_errors"
_HTTP_MIN = 1
_HTTP_MAX = 4
_EVAL_MIN = 1
_EVAL_MAX = 4
_UNREACHABLE = "AI Eval's HTTP connector could not be reached."
_REJECTED = "AI Eval's HTTP connector rejected the request."
_UNREADABLE = "AI Eval's HTTP connector returned an unreadable response."
_UNAUTHORIZED = "The HTTP connector requires a valid access key."


class Day3PanelError(Exception):
    """Raised when the panel cannot use the connector response."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def render_day3_panel(
    metrics: Mapping[str, Evaluator],
    judge_metrics: frozenset[str],
    backend_url: str = DEFAULT_BACKEND_URL,
    access_key: str | None = None,
) -> list[CaseEvaluation] | None:
    """Collect, evaluate, and retry execution errors. Return a fresh run."""

    http_workers, eval_workers = _sliders()
    prompts = _prompt_inputs()
    if st.button("Collect responses", key="day3_collect"):
        _collect(prompts, http_workers, backend_url, access_key)
    _show_messages()
    captured = _stored_captured()
    _show_preview(captured)
    finished = _run_actions(captured, metrics, judge_metrics, eval_workers)
    _show_latency(_stored_records())
    return finished


def render_concurrent_collection(
    backend_url: str = DEFAULT_BACKEND_URL,
    access_key: str | None = None,
) -> list[CapturedApplicationOutput]:
    """Collect HTTP outputs concurrently and return the stored captures.

    Evaluation is left to the host app, which owns the metric picker and
    the evaluation concurrency control.
    """

    target = os.environ.get("AI_EVAL_TARGET_URL", "").strip()
    st.text_input(
        "Application endpoint",
        value=target or "Not configured",
        disabled=True,
        help=(
            "Set AI_EVAL_TARGET_URL in the backend's .env. It is fixed on the "
            "server so the connector cannot be pointed at arbitrary URLs."
        ),
        key="day3_endpoint_display",
    )
    prompts = _prompt_inputs()
    st.caption("AI Eval will send these prompts to the configured application.")
    http_workers = st.slider(
        "Concurrent HTTP requests",
        min_value=_HTTP_MIN,
        max_value=_HTTP_MAX,
        value=2,
        help="How many prompts are sent to the application at once.",
        key="day3_http_workers",
    )
    if st.button("Collect responses", key="day3_collect"):
        _collect(prompts, int(http_workers), backend_url, access_key)
    _show_messages()
    captured = _stored_captured()
    _show_preview(captured)
    return captured


def _sliders() -> tuple[int, int]:
    """Choose how many requests and evaluations may overlap."""

    left, right = st.columns(2)
    http_workers = left.slider(
        "Concurrent HTTP requests",
        min_value=_HTTP_MIN,
        max_value=_HTTP_MAX,
        value=2,
        key="day3_http_workers",
    )
    eval_workers = right.slider(
        "Concurrent evaluations",
        min_value=_EVAL_MIN,
        max_value=_EVAL_MAX,
        value=2,
        key="day3_eval_workers",
    )
    return int(http_workers), int(eval_workers)


def _prompt_inputs() -> list[HttpPrompt]:
    """Read prompts and optional expected answers."""

    prompts_text = st.text_area(
        "Test questions (one per line)",
        placeholder="What is Python?\nExplain vector databases.",
        height=120,
        key="day3_prompts",
    )
    expected_text = st.text_area(
        "Expected outputs · optional",
        placeholder="One expected output per line, aligned with the prompts",
        height=80,
        key="day3_expected",
    )
    return prompts_from_lines(prompts_text, expected_text)


def _run_actions(
    captured: Sequence[CapturedApplicationOutput],
    metrics: Mapping[str, Evaluator],
    judge_metrics: frozenset[str],
    eval_workers: int,
) -> list[CaseEvaluation] | None:
    """Evaluate captured outputs or retry only ERROR results."""

    finished: list[CaseEvaluation] | None = None
    if st.button(
        "Run evaluations",
        key="day3_run",
        disabled=not captured or not metrics,
    ):
        finished = _evaluate(captured, metrics, judge_metrics, eval_workers)
        st.session_state[DAY3_RECORDS_KEY] = finished
    records = _stored_records()
    if st.button(
        "Retry execution errors",
        key="day3_retry",
        disabled=not _has_error(records),
    ):
        finished = retry_errored_results(
            records,
            metrics,
            max_workers=eval_workers,
            judge_metrics=set(judge_metrics),
        )
        st.session_state[DAY3_RECORDS_KEY] = finished
    return finished


def _collect(
    prompts: Sequence[HttpPrompt],
    max_concurrency: int,
    backend_url: str,
    access_key: str | None,
) -> None:
    """Store connector successes and isolated request errors."""

    if not prompts:
        _store_failure("Enter at least one prompt.")
        return
    if len(prompts) > 10:
        _store_failure("Collect at most 10 prompts at a time.")
        return
    try:
        response = _post_collection(
            prompts,
            max_concurrency,
            backend_url,
            access_key,
        )
    except Day3PanelError as exc:
        _store_failure(exc.message)
        return
    except httpx.HTTPError:
        _store_failure(_UNREACHABLE)
        return
    st.session_state[DAY3_CAPTURED_KEY] = response.captured
    st.session_state[DAY3_ERRORS_KEY] = [
        f"{item.index + 1}. {item.message}" for item in response.errors
    ]


def _post_collection(
    prompts: Sequence[HttpPrompt],
    max_concurrency: int,
    backend_url: str,
    access_key: str | None,
) -> HttpCollectResponse:
    """Call the concurrent connector and validate its payload."""

    response = httpx.post(
        _collect_url(backend_url),
        json={
            "prompts": [prompt.model_dump() for prompt in prompts],
            "max_concurrency": max_concurrency,
        },
        headers=_headers(access_key),
        timeout=COLLECT_TIMEOUT_SECONDS,
    )
    if response.status_code == 401:
        raise Day3PanelError(_UNAUTHORIZED)
    if response.status_code >= 400:
        raise Day3PanelError(_REJECTED)
    try:
        return HttpCollectResponse.model_validate(response.json())
    except ValueError as exc:
        raise Day3PanelError(_UNREADABLE) from exc


def _evaluate(
    captured: Sequence[CapturedApplicationOutput],
    metrics: Mapping[str, Evaluator],
    judge_metrics: frozenset[str],
    max_workers: int,
) -> list[CaseEvaluation]:
    """Judge captured cases and keep application telemetry attached."""

    progress = st.progress(0.0, text="Starting evaluations...")

    def update_progress(done: int, total: int) -> None:
        fraction = 0.0 if total == 0 else done / total
        progress.progress(fraction, text=f"Completed {done} of {total}")

    records = run_evaluations_concurrent(
        [item.case for item in captured],
        metrics,
        max_workers=max_workers,
        judge_metrics=set(judge_metrics),
        on_progress=update_progress,
    )
    for record, item in zip(records, captured, strict=True):
        record.application_telemetry = item.application_telemetry
    return records


def _show_preview(captured: Sequence[CapturedApplicationOutput]) -> None:
    """Show each captured answer and its application latency."""

    if not captured:
        st.caption("Collect responses to preview application latency.")
        return
    for item in captured:
        latency = _format_ms(item.application_telemetry.latency_ms)
        st.caption(f"{item.case.input}: {item.case.actual_output} · {latency}")


def _show_latency(records: Sequence[CaseEvaluation]) -> None:
    """Show application and judge latency as separate summaries."""

    if not records:
        return
    report = build_latency_report(records)
    st.caption(
        "Application average "
        f"{_format_ms(report.application.avg_ms)}, "
        f"P95 {_format_ms(report.application.p95_ms)}"
    )
    st.caption(
        "Judge average "
        f"{_format_ms(report.judge.avg_ms)}, "
        f"P95 {_format_ms(report.judge.p95_ms)}"
    )


def _show_messages() -> None:
    """Show connector errors from the latest collection."""

    for message in st.session_state.get(DAY3_ERRORS_KEY, []):
        st.warning(str(message))


def _store_failure(message: str) -> None:
    """Clear captured outputs and show one safe message."""

    st.session_state[DAY3_CAPTURED_KEY] = []
    st.session_state[DAY3_ERRORS_KEY] = [message]


def _stored_captured() -> list[CapturedApplicationOutput]:
    """Return captured outputs stored for this session."""

    stored = st.session_state.get(DAY3_CAPTURED_KEY, [])
    if not isinstance(stored, list):
        return []
    return [
        item
        for item in stored
        if isinstance(item, CapturedApplicationOutput)
    ]


def _stored_records() -> list[CaseEvaluation]:
    """Return the latest concurrent evaluation records."""

    stored = st.session_state.get(DAY3_RECORDS_KEY, [])
    if not isinstance(stored, list):
        return []
    return [item for item in stored if isinstance(item, CaseEvaluation)]


def _has_error(records: Sequence[CaseEvaluation]) -> bool:
    """Return whether any metric execution crashed."""

    return any(
        result.status == EvaluationStatus.ERROR
        for record in records
        for result in record.results
    )


def _collect_url(backend_url: str) -> str:
    """Return the concurrent collection URL for the configured backend."""

    configured = backend_url.strip() or os.environ.get(
        "AI_EVAL_BACKEND_URL",
        DEFAULT_BACKEND_URL,
    )
    return configured.rstrip("/") + CONCURRENT_PATH


def _headers(access_key: str | None) -> dict[str, str]:
    """Send the backend key only when the caller supplied one."""

    if access_key is None or not access_key.strip():
        return {}
    return {"X-AI-Eval-Key": access_key.strip()}


def _format_ms(value: float | None) -> str:
    """Render a latency, or say that it is unavailable."""

    if value is None:
        return "unavailable"
    return f"{value:.1f} ms"
