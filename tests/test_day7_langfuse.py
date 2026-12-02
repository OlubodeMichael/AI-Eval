"""Offline tests for the Langfuse trace importer. No network, no judges."""

import json
from collections.abc import Iterator
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ai_eval.adapters import langfuse_adapter
from ai_eval.adapters.langfuse_adapter import (
    build_imported_trace,
    check_tool_selection,
    import_roots,
    mask_snippet,
    preview_roots,
)
from ai_eval.adapters.langfuse_models import (
    ImportRequest,
    ImportResponse,
    LangfuseConfigError,
    LangfuseSettings,
    PreviewRequest,
    ToolCall,
    ToolSelectionStatus,
)
from ai_eval.api.langfuse_routes import get_langfuse_client
from ai_eval.api.main import app
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.evaluators.models import EvaluationStatus
from ai_eval.reporting.performance import build_performance_report
from ai_eval.runner.parallel import run_evaluations_concurrent
from examples.day7_offline_demo import WINDOW, sample_client, sample_handler

PREVIEW_PATH = "/api/v2/connectors/langfuse/preview"
IMPORT_PATH = "/api/v2/connectors/langfuse/import"
WINDOW_JSON = {
    "from_start_time": "2026-11-30T00:00:00Z",
    "to_start_time": "2026-12-02T00:00:00Z",
}
ENV = {
    "LANGFUSE_HOST": "https://cloud.langfuse.com",
    "LANGFUSE_PUBLIC_KEY": "pk-lf-public",
    "LANGFUSE_SECRET_KEY": "sk-lf-very-secret",
    "AI_EVAL_ACCESS_KEY": "local-key",
}


def _root(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": "r",
        "traceId": "t",
        "type": "AGENT",
        "startTime": "2026-12-01T10:00:00Z",
        "endTime": "2026-12-01T10:00:01Z",
        "input": '{"question": "Q?"}',
        "output": '{"answer": "A."}',
    }
    row.update(overrides)
    return row


def _generation(obs_id: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": obs_id,
        "traceId": "t",
        "parentObservationId": "r",
        "type": "GENERATION",
        "startTime": "2026-12-01T10:00:00.2Z",
        "endTime": "2026-12-01T10:00:00.5Z",
        "model": "model-a",
        "usageDetails": {"input": 10, "output": 5, "total": 15},
        "totalCost": "0.001",
    }
    row.update(overrides)
    return row


# ------------------------------ Configuration -------------------------------


def test_settings_require_https_except_local_or_explicit_override() -> None:
    base = {"public_key": "pk", "secret_key": "sk", "access_key": "k"}

    assert LangfuseSettings(host="https://cloud.langfuse.com/", **base).host == (
        "https://cloud.langfuse.com"
    )
    assert LangfuseSettings(host="http://localhost:3000", **base)
    assert LangfuseSettings(host="http://langfuse:3000", allow_insecure_http=True, **base)
    with pytest.raises(ValidationError):
        LangfuseSettings(host="http://langfuse.example.com", **base)


def test_missing_configuration_names_variables_without_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-very-secret")

    with pytest.raises(LangfuseConfigError) as error:
        LangfuseSettings.from_env()

    assert "LANGFUSE_HOST" in error.value.message
    assert "AI_EVAL_ACCESS_KEY" in error.value.message
    assert "sk-lf-very-secret" not in error.value.message


@pytest.mark.parametrize(
    "window",
    [
        {"from_start_time": "2026-11-01T00:00:00", "to_start_time": "2026-11-02T00:00:00"},
        {"from_start_time": "2026-12-02T00:00:00Z", "to_start_time": "2026-12-01T00:00:00Z"},
        {"from_start_time": "2026-10-01T00:00:00Z", "to_start_time": "2026-11-15T00:00:00Z"},
    ],
)
def test_windows_must_be_aware_ordered_and_bounded(window: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        PreviewRequest.model_validate(window)


# --------------------------------- Preview ----------------------------------


def test_preview_follows_empty_cursor_pages_and_masks_snippets() -> None:
    with sample_client() as client:
        preview = preview_roots(client, PreviewRequest(**WINDOW))

    ids = [item.root_observation_id for item in preview.items]
    assert ids == ["root-1", "root-2"]  # root-3 has not finished
    assert preview.next_cursor == "preview-page-3"
    masked = preview.items[1].input_snippet
    assert "jane.doe@example.com" not in masked
    assert "abc.def.ghi" not in masked


def test_preview_sends_v2_parameters() -> None:
    seen: list[httpx.QueryParams] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params)
        return httpx.Response(200, json={"data": [], "meta": {}})

    client = httpx.Client(base_url="https://lf.test", transport=httpx.MockTransport(handle))
    preview_roots(client, PreviewRequest(**WINDOW, limit=5))

    params = seen[0]
    assert params["isRootObservation"] == "true"
    assert params["fromStartTime"] == "2026-11-30T00:00:00Z"
    assert params["toStartTime"] == "2026-12-02T00:00:00Z"
    assert params["limit"] == "5"
    assert "io" in params["fields"].split(",")


def test_snippet_masking_covers_keys() -> None:
    assert mask_snippet("key sk-lf-abc123 here") == "key [key] here"


# --------------------------------- Import -----------------------------------


def test_import_rebuilds_the_selected_branch_only() -> None:
    with sample_client() as client:
        result = import_roots(client, ImportRequest(**WINDOW, root_observation_ids=["root-1"]))

    item = result.imported[0]
    assert item.case.input == "Where is order 1042?"
    assert item.case.actual_output.startswith("Our policy says")
    assert item.case.expected_output is None
    assert item.case.context == ["Returns are accepted within 30 days."]
    assert [call.name for call in item.tool_calls] == ["search_policy"]
    assert item.tool_calls[0].input == '{"query": "order 1042 status"}'
    assert item.observation_count == 5  # root + 4 descendants, not the other branch
    telemetry = item.application_telemetry
    assert telemetry.source == "langfuse"
    assert telemetry.trace_id == "trace-1042"
    assert telemetry.request_id == "root-1"
    assert telemetry.latency_ms == 2500.0
    assert telemetry.model_name == "gpt-4.1-mini"
    assert telemetry.provider is None
    assert (telemetry.usage.input_tokens, telemetry.usage.output_tokens) == (720, 100)
    assert telemetry.cost.amount_usd == Decimal("0.000448")
    assert telemetry.cost.source == "estimated"


def test_unknown_root_is_an_isolated_error() -> None:
    with sample_client() as client:
        result = import_roots(
            client, ImportRequest(**WINDOW, root_observation_ids=["root-1", "missing"])
        )

    assert len(result.imported) == 1
    assert result.errors[0].root_observation_id == "missing"
    assert "window" in result.errors[0].message


def test_multi_model_trace_gets_no_single_identity() -> None:
    trace = build_imported_trace(
        _root(),
        [_root(), _generation("g1"), _generation("g2", model="model-b")],
    )

    assert trace.application_telemetry.model_name is None
    assert any("Several models" in warning for warning in trace.warnings)
    assert trace.application_telemetry.usage.total_tokens == 30


def test_missing_breakdown_and_cost_stay_unknown() -> None:
    trace = build_imported_trace(
        _root(),
        [_root(), _generation("g1"), _generation("g2", usageDetails={"total": 9}, totalCost=None)],
    )

    usage = trace.application_telemetry.usage
    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.total_tokens == 24
    assert trace.application_telemetry.cost is None
    assert any("breakdown" in warning for warning in trace.warnings)


def test_exclusive_usage_buckets_are_added_back() -> None:
    gen = _generation("g1", usageDetails={"input": 10, "input_cached_tokens": 90, "output": 5})

    usage = build_imported_trace(_root(), [_root(), gen]).application_telemetry.usage

    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (100, 5, 105)


def test_observation_cap_withholds_totals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(langfuse_adapter, "MAX_TRACE_OBSERVATIONS", 2)
    with sample_client() as client:
        item = import_roots(
            client, ImportRequest(**WINDOW, root_observation_ids=["root-1"])
        ).imported[0]

    assert item.application_telemetry.usage is None
    assert item.application_telemetry.cost is None
    assert any("incomplete" in warning for warning in item.warnings)


def test_root_without_output_is_not_fabricated() -> None:
    with pytest.raises(langfuse_adapter.LangfuseRequestError):
        build_imported_trace(_root(output=None), [_root(output=None)])


def test_chat_message_shapes_are_read() -> None:
    root = _root(
        input=json.dumps([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello?"},
        ]),
        output=json.dumps({"role": "assistant", "content": "Hi."}),
    )

    trace = build_imported_trace(root, [root])

    assert trace.case.input == "Hello?"
    assert trace.case.actual_output == "Hi."


# ------------------------------- Tool check ---------------------------------


def _calls(*names: str) -> list[ToolCall]:
    return [
        ToolCall(
            observation_id=str(index), name=name, input=None, output=None, level=None,
            status_message=None, start_time=None, end_time=None, latency_ms=None,
        )
        for index, name in enumerate(names)
    ]


def test_tool_selection_rules() -> None:
    assert check_tool_selection(_calls("a")).status == ToolSelectionStatus.NOT_EVALUATED
    assert check_tool_selection(_calls("a"), ["a"]).status == ToolSelectionStatus.PASSED
    wrong = check_tool_selection(_calls("search_policy"), ["get_order_status"])
    assert wrong.status == ToolSelectionStatus.FAILED
    assert wrong.unexpected_tools == ["search_policy"]
    assert check_tool_selection([], ["a"]).status == ToolSelectionStatus.FAILED


# --------------------------------- Routes -----------------------------------


@pytest.fixture
def configured(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    app.dependency_overrides[get_langfuse_client] = sample_client
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_routes_require_the_access_key(configured: TestClient) -> None:
    body = {**WINDOW_JSON, "limit": 5}

    assert configured.post(PREVIEW_PATH, json=body).status_code == 401
    wrong = configured.post(PREVIEW_PATH, json=body, headers={"X-AI-Eval-Key": "nope"})
    assert wrong.status_code == 401


def test_preview_and_import_routes(configured: TestClient) -> None:
    headers = {"X-AI-Eval-Key": "local-key"}

    preview = configured.post(PREVIEW_PATH, json=WINDOW_JSON, headers=headers)
    imported = configured.post(
        IMPORT_PATH,
        json={**WINDOW_JSON, "root_observation_ids": ["root-1"]},
        headers=headers,
    )

    assert preview.status_code == 200
    assert imported.status_code == 200
    for response in (preview, imported):
        assert "sk-lf-very-secret" not in response.text
        assert "pk-lf-public" not in response.text
    assert ImportResponse.model_validate(imported.json()).imported[0].trace_id == "trace-1042"


def test_request_cannot_choose_the_langfuse_host(configured: TestClient) -> None:
    response = configured.post(
        PREVIEW_PATH,
        json={**WINDOW_JSON, "host": "https://evil.example"},
        headers={"X-AI-Eval-Key": "local-key"},
    )

    assert response.status_code == 422


def test_unconfigured_server_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV:
        monkeypatch.delenv(name, raising=False)

    response = TestClient(app).post(PREVIEW_PATH, json=WINDOW_JSON)

    assert response.status_code == 503


def test_rejected_langfuse_keys_become_502(configured: TestClient) -> None:
    app.dependency_overrides[get_langfuse_client] = lambda: httpx.Client(
        base_url="https://lf.test",
        transport=httpx.MockTransport(lambda request: httpx.Response(401)),
    )

    response = configured.post(
        PREVIEW_PATH, json=WINDOW_JSON, headers={"X-AI-Eval-Key": "local-key"}
    )

    assert response.status_code == 502
    assert "rejected" in response.json()["detail"]


def test_earlier_routes_are_still_registered() -> None:
    paths = app.openapi()["paths"]

    for path in (
        PREVIEW_PATH,
        IMPORT_PATH,
        "/api/v2/connectors/http/collect",
        "/api/v2/connectors/http/collect-concurrent",
        "/api/v2/telemetry/usage/summary",
        "/api/v2/telemetry/cost/summary",
        "/api/v2/analytics/performance/summary",
    ):
        assert path in paths


# ------------------------------- End to end ---------------------------------


def test_imported_cases_run_through_ai_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    assert sample_handler  # the same mocked Langfuse used by the demo
    with sample_client() as client:
        imported = import_roots(
            client, ImportRequest(**WINDOW, root_observation_ids=["root-1"])
        ).imported

    cases = [item.case for item in imported]
    records = run_evaluations_concurrent(cases, {"exact_match": evaluate_exact_match})
    for record, item in zip(records, imported, strict=True):
        record.application_telemetry = item.application_telemetry

    # No expected answer was invented, so exact match cannot run.
    assert records[0].results[0].status == EvaluationStatus.SKIPPED
    _enriched, report = build_performance_report(records)
    assert report.latency.application.avg_ms == 2500.0
    assert report.costs.application.known_subtotal_usd == Decimal("0.000448")


# ---------------------------- Tool selection metric ---------------------------


def test_tool_selection_metric_skips_without_evidence_or_rule() -> None:
    from ai_eval.evaluators.tool_selection import (
        NO_EVIDENCE_REASON,
        NO_RULE_REASON,
        evidence_key,
        make_tool_selection_evaluator,
    )

    with sample_client() as client:
        item = import_roots(
            client, ImportRequest(**WINDOW, root_observation_ids=["root-1"])
        ).imported[0]
    evidence = {evidence_key(item.case): item.tool_calls}
    other = item.case.model_copy(update={"actual_output": "Different answer."})

    no_rule = make_tool_selection_evaluator(evidence, [])(item.case)
    no_evidence = make_tool_selection_evaluator(evidence, ["get_order_status"])(other)
    wrong = make_tool_selection_evaluator(evidence, ["get_order_status"])(item.case)
    right = make_tool_selection_evaluator(evidence, ["search_policy"])(item.case)

    assert (no_rule.status, no_rule.reason) == (EvaluationStatus.SKIPPED, NO_RULE_REASON)
    assert (no_evidence.status, no_evidence.reason) == (
        EvaluationStatus.SKIPPED,
        NO_EVIDENCE_REASON,
    )
    assert wrong.status == EvaluationStatus.FAILED
    assert wrong.score == 0.0
    assert "search_policy" in wrong.reason
    assert right.status == EvaluationStatus.PASSED
    assert right.metric == "tool_selection"
