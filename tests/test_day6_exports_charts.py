"""Offline tests for Day 6 aggregate exports and Plotly chart builders."""

import csv
import json
from io import StringIO

from ai_eval.reporting.performance import build_performance_report
from ai_eval.reporting.performance_charts import (
    cost_per_request_chart,
    latency_by_model_chart,
    quality_vs_cost_chart,
    token_usage_chart,
)
from ai_eval.reporting.performance_export import (
    CSV_COLUMNS,
    export_performance_csv,
    export_performance_json,
)
from ai_eval.telemetry.models import TokenUsage
from tests.test_day6_performance import AS_OF, FULL, REGISTRY, _record


def _report():
    records = [
        _record(provider="vendor-a", usage=FULL, latency=120.0),
        _record(provider="vendor-b", usage=FULL, latency=60.0),
        _record(provider="vendor-c", usage=TokenUsage(total_tokens=10), latency=None),
    ]
    return build_performance_report(records, pricing_as_of=AS_OF, pricing=REGISTRY)[1]


def test_json_and_csv_omit_prompt_and_response_text() -> None:
    report = _report()

    as_json = export_performance_json(report)
    as_csv = export_performance_csv(report)

    for text in (as_json, as_csv):
        assert "secret prompt" not in text
        assert "secret answer" not in text
    payload = json.loads(as_json)
    assert payload["costs"]["application"]["known_subtotal_usd"] == "0.008"
    assert payload["pricing_as_of"] == "2026-12-01"


def test_csv_marks_missing_values_as_na() -> None:
    rows = list(csv.DictReader(StringIO(export_performance_csv(_report()))))

    assert tuple(rows[0].keys()) == CSV_COLUMNS
    vendor_c = next(
        row for row in rows
        if row["section"] == "model" and row["provider"] == "vendor-c"
    )
    assert vendor_c["avg_latency_ms"] == "N/A"
    assert vendor_c["known_cost_usd"] == "N/A"
    assert vendor_c["cost_per_request_usd"] == "N/A"
    assert vendor_c["avg_input_tokens"] == "N/A"
    vendor_a = next(
        row for row in rows
        if row["section"] == "model" and row["provider"] == "vendor-a"
    )
    assert vendor_a["cost_per_request_usd"] == "0.006"


def test_charts_leave_out_incomplete_groups() -> None:
    report = _report()

    latency = latency_by_model_chart(report)
    cost = cost_per_request_chart(report)
    tokens = token_usage_chart(report)

    assert latency is not None and cost is not None and tokens is not None
    for fig in (latency, cost, tokens):
        labels = list(fig.data[0].x)
        assert all("vendor-c" not in label for label in labels)
        assert len(labels) == 2
    assert list(cost.data[0].y) == [0.006, 0.002]


def test_quality_vs_cost_uses_one_metric_and_priced_models_only() -> None:
    report = _report()

    fig = quality_vs_cost_chart(report, "exact_match")

    assert fig is not None
    assert len(fig.data[0].x) == 2
    assert quality_vs_cost_chart(report, "no_such_metric") is None


def test_charts_return_none_without_data() -> None:
    _enriched, report = build_performance_report([_record(telemetry=False)])

    assert latency_by_model_chart(report) is None
    assert cost_per_request_chart(report) is None
    assert token_usage_chart(report) is None
    assert quality_vs_cost_chart(report, "exact_match") is None
