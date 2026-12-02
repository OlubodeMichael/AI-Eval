"""Read traces from Langfuse Observations API v2 and rebuild evaluation cases.

Langfuse is only a trace source. This module never calls a judge and never
uses Langfuse evaluation, dataset, or scoring APIs. It does not invent
data: expected_output stays empty, context comes only from instrumented
RETRIEVER outputs, and token/cost totals are left unknown when any part of
the branch is missing or the observation cap was reached.

API reference: GET /api/public/v2/observations (Langfuse Cloud and
self-hosted v4+). Rows are newest first; a page may be empty while
``meta.cursor`` is still set, so pagination always follows the cursor.
"""

import json
import logging
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from decimal import Decimal, InvalidOperation

import httpx
from pydantic import ValidationError

from ai_eval.adapters.langfuse_models import (
    ImportedTrace,
    ImportFailure,
    ImportRequest,
    ImportResponse,
    PreviewItem,
    PreviewRequest,
    PreviewResponse,
    TimeWindow,
    ToolCall,
    ToolSelectionResult,
    ToolSelectionStatus,
)
from ai_eval.datasets.models import EvaluationCase
from ai_eval.telemetry.models import ApplicationTelemetry, CostRecord, TokenUsage

logger = logging.getLogger(__name__)

OBSERVATIONS_PATH = "/api/public/v2/observations"
PREVIEW_FIELDS = "core,basic,io"
IMPORT_FIELDS = "core,basic,io,metadata,model,usage"
TRACE_PAGE_LIMIT = 1000
MAX_TRACE_OBSERVATIONS = 5000
MAX_PAGES = 25
SNIPPET_LENGTH = 200
_USAGE_TYPES = {"GENERATION", "EMBEDDING"}
_INPUT_KEYS = ("question", "input", "query", "prompt", "message", "text", "content")
_OUTPUT_KEYS = ("answer", "output", "response", "result", "text", "content", "message")
_CONTEXT_KEYS = ("page_content", "content", "text", "document", "chunk")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_BEARER = re.compile(r"(?i)\bbearer\s+[\w\-.~+/=]+")
_SECRET_KEYS = re.compile(r"\b(?:sk|pk)-lf-[\w-]+")


class LangfuseRequestError(Exception):
    """A Langfuse call failed. The message is safe to return to callers."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


Observation = Mapping[str, object]


# --------------------------------- Preview ----------------------------------


def preview_roots(client: httpx.Client, request: PreviewRequest) -> PreviewResponse:
    """Return completed root observations, masked and truncated."""

    params = {
        **_window_params(request),
        "isRootObservation": "true",
        "fields": PREVIEW_FIELDS,
        "limit": str(request.limit),
    }
    rows, cursor = _first_non_empty_page(client, params, request.cursor)
    items = [_preview_item(row) for row in rows if row.get("endTime")]
    return PreviewResponse(items=items, next_cursor=cursor)


def _first_non_empty_page(
    client: httpx.Client,
    params: dict[str, str],
    cursor: str | None,
) -> tuple[list[Observation], str | None]:
    """Follow cursors past empty pages, up to a bounded number of pages."""

    for _ in range(MAX_PAGES):
        rows, cursor = _fetch_page(client, params, cursor)
        if rows or cursor is None:
            return rows, cursor
    return [], cursor


def _preview_item(row: Observation) -> PreviewItem:
    """Build one preview row without full text."""

    return PreviewItem(
        root_observation_id=str(row.get("id")),
        trace_id=str(row.get("traceId")),
        name=_optional_text(row.get("name")),
        type=_optional_text(row.get("type")),
        start_time=_optional_text(row.get("startTime")),
        end_time=_optional_text(row.get("endTime")),
        input_snippet=_snippet(_text_from(row.get("input"), prefer_role="user")),
        output_snippet=_snippet(_text_from(row.get("output"), prefer_role="assistant")),
    )


def mask_snippet(text: str) -> str:
    """Mask common emails, bearer tokens, and Langfuse keys.

    This is not a complete personal-data scrubber.
    """

    masked = _EMAIL.sub("[email]", text)
    masked = _BEARER.sub("Bearer [redacted]", masked)
    return _SECRET_KEYS.sub("[key]", masked)


def _snippet(text: str | None) -> str | None:
    """Return a masked, truncated preview of text."""

    if text is None:
        return None
    masked = mask_snippet(" ".join(text.split()))
    if len(masked) <= SNIPPET_LENGTH:
        return masked
    return masked[: SNIPPET_LENGTH - 1] + "…"


# --------------------------------- Import -----------------------------------


def import_roots(client: httpx.Client, request: ImportRequest) -> ImportResponse:
    """Verify each selected root, fetch its trace, and rebuild its branch."""

    imported: list[ImportedTrace] = []
    errors: list[ImportFailure] = []
    for root_id in request.root_observation_ids:
        try:
            imported.append(_import_one(client, request, root_id))
        except LangfuseRequestError as exc:
            if exc.status_code in {401, 403}:
                raise
            errors.append(ImportFailure(root_observation_id=root_id, message=exc.message))
    return ImportResponse(imported=imported, errors=errors)


def _import_one(
    client: httpx.Client,
    window: TimeWindow,
    root_id: str,
) -> ImportedTrace:
    """Import one root observation, or raise a safe per-root error."""

    root = _find_root(client, window, root_id)
    trace_id = _optional_text(root.get("traceId"))
    if trace_id is None:
        raise LangfuseRequestError("The root observation has no trace ID.", 422)
    observations, capped = _trace_observations(client, window, trace_id)
    by_id = {str(row.get("id")): row for row in observations}
    by_id[root_id] = {**by_id.get(root_id, {}), **root}
    return build_imported_trace(by_id[root_id], list(by_id.values()), capped=capped)


def _find_root(client: httpx.Client, window: TimeWindow, root_id: str) -> Observation:
    """Confirm the root exists, is completed, and started inside the window."""

    params = {
        **_window_params(window),
        "filter": json.dumps(
            [{"type": "string", "column": "id", "operator": "=", "value": root_id}]
        ),
        "fields": IMPORT_FIELDS,
        "limit": "1",
    }
    for row in _iterate_rows(client, params, max_rows=1):
        if str(row.get("id")) == root_id:
            if not row.get("endTime"):
                raise LangfuseRequestError(
                    "The root observation has not finished yet.", 422
                )
            return row
    raise LangfuseRequestError(
        "No observation with this ID started inside the requested window.", 404
    )


def _trace_observations(
    client: httpx.Client,
    window: TimeWindow,
    trace_id: str,
) -> tuple[list[Observation], bool]:
    """Fetch every observation of a trace inside the window, up to a cap."""

    params = {
        **_window_params(window),
        "traceId": trace_id,
        "fields": IMPORT_FIELDS,
        "limit": str(TRACE_PAGE_LIMIT),
    }
    rows = list(_iterate_rows(client, params, max_rows=MAX_TRACE_OBSERVATIONS + 1))
    capped = len(rows) > MAX_TRACE_OBSERVATIONS
    return rows[:MAX_TRACE_OBSERVATIONS], capped


def build_imported_trace(
    root: Observation,
    observations: Sequence[Observation],
    *,
    capped: bool = False,
) -> ImportedTrace:
    """Rebuild one root's physical descendants into case, telemetry, and tools."""

    root_id = str(root.get("id"))
    branch = _descendants(root_id, observations)
    warnings: list[str] = []
    case = _case(root, branch)
    if capped:
        warnings.append(
            f"The trace has more than {MAX_TRACE_OBSERVATIONS} observations. "
            "The branch may be incomplete, so token and cost totals are not reported."
        )
    unfinished = [row for row in branch if not row.get("endTime")]
    if unfinished:
        warnings.append(
            f"{len(unfinished)} observation(s) in the branch have not finished; "
            "the trace may be incomplete."
        )
    if not case.context:
        warnings.append(
            "No instrumented RETRIEVER output was found, so context is empty."
        )
    warnings.append(
        "expected_output is empty. Supply your own reference answer if a "
        "metric needs one; it is never taken from the trace."
    )
    telemetry = _telemetry(root, branch, capped=capped, warnings=warnings)
    return ImportedTrace(
        root_observation_id=root_id,
        trace_id=str(root.get("traceId")),
        case=case,
        application_telemetry=telemetry,
        tool_calls=[_tool_call(row) for row in branch if row.get("type") == "TOOL"],
        observation_count=len(branch) + 1,
        warnings=warnings,
    )


def _descendants(root_id: str, observations: Sequence[Observation]) -> list[Observation]:
    """Return the root's physical descendants, oldest first."""

    children: dict[str, list[Observation]] = {}
    for row in observations:
        parent = row.get("parentObservationId")
        if parent:
            children.setdefault(str(parent), []).append(row)
    branch: list[Observation] = []
    stack = [root_id]
    seen = {root_id}
    while stack:
        for child in children.get(stack.pop(), []):
            child_id = str(child.get("id"))
            if child_id in seen:
                continue
            seen.add(child_id)
            branch.append(child)
            stack.append(child_id)
    return sorted(branch, key=lambda row: str(row.get("startTime") or ""))


def _case(root: Observation, branch: Sequence[Observation]) -> EvaluationCase:
    """Build a V1 case from the root's own input and output."""

    user_input = _text_from(root.get("input"), prefer_role="user")
    output = _text_from(root.get("output"), prefer_role="assistant")
    if not user_input or not output:
        raise LangfuseRequestError(
            "The root observation has no readable input and output. Make sure "
            "the application records them on its root span.",
            422,
        )
    try:
        return EvaluationCase(
            input=user_input,
            actual_output=output,
            context=_context(branch),
        )
    except ValidationError as exc:
        raise LangfuseRequestError(
            "The root observation could not be stored as an evaluation case.", 422
        ) from exc


def _context(branch: Sequence[Observation]) -> list[str]:
    """Collect passages only from instrumented RETRIEVER outputs."""

    passages: list[str] = []
    for row in branch:
        if row.get("type") != "RETRIEVER":
            continue
        passages.extend(_passages(_parse(row.get("output"))))
    return [passage for passage in passages if passage.strip()]


def _passages(value: object) -> list[str]:
    """Read retrieved passages from common shapes."""

    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()]
    if isinstance(value, list):
        return [text for item in value for text in _passages(item)]
    if isinstance(value, dict):
        for key in _CONTEXT_KEYS:
            if isinstance(value.get(key), str):
                return [value[key].strip()]
        for key in ("documents", "results", "chunks", "context"):
            if key in value:
                return _passages(value[key])
        return [json.dumps(value, ensure_ascii=False, sort_keys=True)]
    return [str(value)]


def _tool_call(row: Observation) -> ToolCall:
    """Keep the raw tool evidence."""

    return ToolCall(
        observation_id=str(row.get("id")),
        name=_optional_text(row.get("name")),
        input=_raw_text(row.get("input")),
        output=_raw_text(row.get("output")),
        level=_optional_text(row.get("level")),
        status_message=_optional_text(row.get("statusMessage")),
        start_time=_optional_text(row.get("startTime")),
        end_time=_optional_text(row.get("endTime")),
        latency_ms=_latency_ms(row),
    )


# -------------------------------- Telemetry ---------------------------------


def _telemetry(
    root: Observation,
    branch: Sequence[Observation],
    *,
    capped: bool,
    warnings: list[str],
) -> ApplicationTelemetry:
    """Latency, unambiguous model identity, measured usage, and cost."""

    model_rows = [row for row in [root, *branch] if row.get("type") in _USAGE_TYPES]
    return ApplicationTelemetry(
        source="langfuse",
        model_name=_single_model(model_rows, warnings),
        latency_ms=_latency_ms(root),
        usage=None if capped else _usage(model_rows, warnings),
        cost=None if capped else _cost(model_rows, warnings),
        request_id=str(root.get("id")),
        trace_id=_optional_text(root.get("traceId")),
    )


def _single_model(rows: Sequence[Observation], warnings: list[str]) -> str | None:
    """Return a model name only when exactly one model was used."""

    models = sorted({text for row in rows if (text := _optional_text(row.get("model")))})
    if len(models) > 1:
        warnings.append(
            "Several models were used (" + ", ".join(models) + "); no single "
            "model identity is recorded."
        )
        return None
    if rows and not models:
        warnings.append("The model generations do not name a model.")
    if models:
        warnings.append(
            "Langfuse does not report the provider, so provider stays empty."
        )
    return models[0] if models else None


def _usage(rows: Sequence[Observation], warnings: list[str]) -> TokenUsage | None:
    """Sum provider-reported tokens across generations, or leave them unknown."""

    if not rows:
        warnings.append("No GENERATION or EMBEDDING observations, so no token usage.")
        return None
    inputs: list[int] = []
    outputs: list[int] = []
    totals: list[int] = []
    for row in rows:
        details = row.get("usageDetails")
        if not isinstance(details, dict) or not details:
            continue
        counts = {key: _int(value) for key, value in details.items()}
        if any(value is None for value in counts.values()):
            continue
        input_count = _bucket_sum(counts, "input")
        output_count = _bucket_sum(counts, "output")
        if input_count is not None:
            inputs.append(input_count)
        if output_count is not None:
            outputs.append(output_count)
        buckets = {k: v for k, v in counts.items() if k != "total"}
        totals.append(counts["total"] if "total" in counts else sum(buckets.values()))
    complete = len(rows)
    if len(inputs) < complete or len(outputs) < complete:
        warnings.append(
            "Some generations have no input/output token breakdown; the "
            "breakdown is left unknown."
        )
    if not totals and not inputs and not outputs:
        return None
    return TokenUsage(
        input_tokens=sum(inputs) if len(inputs) == complete else None,
        output_tokens=sum(outputs) if len(outputs) == complete else None,
        total_tokens=sum(totals) if len(totals) == complete else None,
    )


def _bucket_sum(counts: Mapping[str, int | None], prefix: str) -> int | None:
    """Add ``input`` plus its exclusive ``input_*`` buckets."""

    keys = [key for key in counts if key == prefix or key.startswith(prefix + "_")]
    if not keys:
        return None
    return sum(counts[key] or 0 for key in keys)


def _cost(rows: Sequence[Observation], warnings: list[str]) -> CostRecord | None:
    """Sum Langfuse costs only when every generation has one."""

    if not rows:
        return None
    amounts = [_decimal(row.get("totalCost")) for row in rows]
    if any(amount is None for amount in amounts):
        warnings.append(
            "Some generations have no cost in Langfuse, so no cost total is reported."
        )
        return None
    return CostRecord(
        amount_usd=sum((amount for amount in amounts if amount is not None), Decimal(0)),
        source="estimated",
        pricing_version="langfuse",
    )


def _latency_ms(row: Observation) -> float | None:
    """Milliseconds from start to end, or None when either is missing."""

    start = _timestamp(row.get("startTime"))
    end = _timestamp(row.get("endTime"))
    if start is None or end is None or end < start:
        return None
    return (end - start).total_seconds() * 1000


# --------------------------------- Paging -----------------------------------


def _iterate_rows(
    client: httpx.Client,
    params: dict[str, str],
    *,
    max_rows: int,
) -> Iterator[Observation]:
    """Yield rows across pages, following cursors through empty pages."""

    cursor: str | None = None
    produced = 0
    for _ in range(MAX_PAGES + max_rows // TRACE_PAGE_LIMIT):
        rows, cursor = _fetch_page(client, params, cursor)
        for row in rows:
            yield row
            produced += 1
            if produced >= max_rows:
                return
        if cursor is None:
            return


def _fetch_page(
    client: httpx.Client,
    params: dict[str, str],
    cursor: str | None,
) -> tuple[list[Observation], str | None]:
    """GET one page and return its rows and the continuation cursor."""

    query = dict(params)
    if cursor:
        query["cursor"] = cursor
    try:
        response = client.get(OBSERVATIONS_PATH, params=query)
    except httpx.TimeoutException as exc:
        raise LangfuseRequestError("Langfuse did not respond before the timeout.", 504) from exc
    except httpx.HTTPError as exc:
        raise LangfuseRequestError("Langfuse could not be reached.", 502) from exc
    if response.status_code in {401, 403}:
        raise LangfuseRequestError(
            "Langfuse rejected the configured API keys.", response.status_code
        )
    if response.status_code >= 400:
        logger.warning("Langfuse returned HTTP %s.", response.status_code)
        raise LangfuseRequestError("Langfuse returned an unsuccessful response.", 502)
    return _page(response)


def _page(response: httpx.Response) -> tuple[list[Observation], str | None]:
    """Read ``data`` and ``meta.cursor`` from a v2 response."""

    try:
        payload = response.json()
    except ValueError as exc:
        raise LangfuseRequestError("Langfuse returned an unreadable response.", 502) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise LangfuseRequestError("Langfuse returned an unexpected response.", 502)
    rows = [row for row in payload["data"] if isinstance(row, dict) and row.get("id")]
    meta = payload.get("meta")
    cursor = meta.get("cursor") if isinstance(meta, dict) else None
    return rows, cursor if isinstance(cursor, str) and cursor else None


def _window_params(window: TimeWindow) -> dict[str, str]:
    """Langfuse start-time bounds: from inclusive, to exclusive."""

    return {
        "fromStartTime": _iso(window.from_start_time),
        "toStartTime": _iso(window.to_start_time),
    }


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


# ------------------------------- Tool check ---------------------------------


def check_tool_selection(
    tool_calls: Sequence[ToolCall],
    allowed_tools: Iterable[str] | None = None,
) -> ToolSelectionResult:
    """Flag unexpected tools, or no expected tool at all.

    Without a developer-supplied rubric the result is NOT_EVALUATED: AI Eval
    does not pretend to know the correct tool. Argument and result
    correctness need their own evaluators.
    """

    allowed = sorted({name.strip() for name in allowed_tools or () if name.strip()})
    observed = [call.name or "(unnamed tool)" for call in tool_calls]
    if not allowed:
        return ToolSelectionResult(
            status=ToolSelectionStatus.NOT_EVALUATED,
            explanation="No allowed-tools rubric was supplied.",
            observed_tools=observed,
            unexpected_tools=[],
        )
    unexpected = sorted({name for name in observed if name not in allowed})
    if unexpected:
        explanation = (
            "Unexpected tool(s) used: " + ", ".join(unexpected)
            + ". Allowed: " + ", ".join(allowed) + "."
        )
        status = ToolSelectionStatus.FAILED
    elif not observed:
        explanation = "No tool was called. Expected one of: " + ", ".join(allowed) + "."
        status = ToolSelectionStatus.FAILED
    else:
        explanation = "Only allowed tools were used."
        status = ToolSelectionStatus.PASSED
    return ToolSelectionResult(
        status=status,
        explanation=explanation,
        observed_tools=observed,
        unexpected_tools=unexpected,
    )


# --------------------------------- Parsing ----------------------------------


def _parse(value: object) -> object:
    """Langfuse returns I/O as raw strings; decode JSON when it is JSON."""

    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if stripped[:1] in {"{", "[", '"'}:
        try:
            return json.loads(stripped)
        except ValueError:
            return value
    return value


def _text_from(value: object, *, prefer_role: str) -> str | None:
    """Pull the readable text out of common input/output shapes."""

    value = _parse(value)
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, list):
        return _text_from_messages(value, prefer_role) or _json_text(value)
    if isinstance(value, dict):
        if isinstance(value.get("messages"), list):
            found = _text_from_messages(value["messages"], prefer_role)
            if found:
                return found
        if isinstance(value.get("choices"), list) and value["choices"]:
            found = _text_from(value["choices"][0], prefer_role=prefer_role)
            if found:
                return found
        keys = _INPUT_KEYS if prefer_role == "user" else _OUTPUT_KEYS
        for key in keys:
            if key in value:
                found = _text_from(value[key], prefer_role=prefer_role)
                if found:
                    return found
        return _json_text(value)
    return str(value)


def _text_from_messages(messages: list[object], role: str) -> str | None:
    """Return the last message content from the preferred role."""

    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == role:
            return _text_from(message.get("content"), prefer_role=role)
    return None


def _json_text(value: object) -> str | None:
    """Compact JSON for structured values with no obvious text field."""

    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return None if text in {"{}", "[]", "null"} else text


def _raw_text(value: object) -> str | None:
    """Keep tool arguments and results as text, exactly as recorded."""

    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    return None


def _decimal(value: object) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() and amount >= 0 else None
