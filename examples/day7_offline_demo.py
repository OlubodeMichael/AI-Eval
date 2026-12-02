"""Offline Day 7 demo: mocked Langfuse -> import -> tool-selection check.

No Langfuse account or network is used. The trace is fictional: an
order-status question answered with the ``search_policy`` tool, while the
rubric allows only ``get_order_status``. The check should print FAILED.

Run with: PYTHONPATH=src uv run python -m examples.day7_offline_demo
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx

from ai_eval.adapters.langfuse_adapter import (
    OBSERVATIONS_PATH,
    check_tool_selection,
    import_roots,
    preview_roots,
)
from ai_eval.adapters.langfuse_models import ImportRequest, PreviewRequest

SAMPLE_PATH = Path(__file__).with_name("sample_langfuse_responses.json")
WINDOW = {
    "from_start_time": datetime(2026, 11, 30, tzinfo=UTC),
    "to_start_time": datetime(2026, 12, 2, tzinfo=UTC),
}


def sample_handler() -> Callable[[httpx.Request], httpx.Response]:
    """Serve the sample pages the way Langfuse's v2 endpoint would."""

    sample = json.loads(SAMPLE_PATH.read_text())
    roots = {row["id"]: row for row in sample["preview_pages"][1]["data"]}
    trace_pages = sample["trace_pages"]

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path != OBSERVATIONS_PATH:
            return httpx.Response(404)
        params = request.url.params
        cursor = params.get("cursor")
        if params.get("isRootObservation") == "true":
            page = sample["preview_pages"][1 if cursor == "preview-page-2" else 0]
            return httpx.Response(200, json=page)
        if "filter" in params:
            wanted = json.loads(params["filter"])[0]["value"]
            rows = [roots[wanted]] if wanted in roots else []
            return httpx.Response(200, json={"data": rows, "meta": {}})
        if params.get("traceId") == "trace-1042":
            page = trace_pages[1 if cursor == "trace-page-2" else 0]
            return httpx.Response(200, json=page)
        return httpx.Response(200, json={"data": [], "meta": {}})

    return handle


def sample_client() -> httpx.Client:
    """An HTTPX client that never leaves the process."""

    return httpx.Client(
        base_url="https://langfuse.example.test",
        transport=httpx.MockTransport(sample_handler()),
    )


def main() -> None:
    with sample_client() as client:
        preview = preview_roots(client, PreviewRequest(**WINDOW, limit=20))
        print("Preview (completed roots only, masked):")
        for item in preview.items:
            print(f"  {item.root_observation_id}: {item.input_snippet}")
        result = import_roots(
            client, ImportRequest(**WINDOW, root_observation_ids=["root-1"])
        )
    item = result.imported[0]
    telemetry = item.application_telemetry
    print("\nImported case:", item.case.input, "->", item.case.actual_output)
    print("Context:", item.case.context)
    print("Tools:", [call.name for call in item.tool_calls])
    print(
        f"Latency {telemetry.latency_ms} ms, model {telemetry.model_name}, "
        f"tokens {telemetry.usage}, cost {telemetry.cost.amount_usd if telemetry.cost else None}"
    )
    check = check_tool_selection(item.tool_calls, allowed_tools=["get_order_status"])
    print(f"\nTool selection: {check.status.value.upper()} - {check.explanation}")
    print("\nWarnings:")
    for warning in item.warnings:
        print("  -", warning)


if __name__ == "__main__":
    main()
