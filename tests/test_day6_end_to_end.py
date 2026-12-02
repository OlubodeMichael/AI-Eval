"""Mock HTTP app -> captured telemetry -> evaluation -> costed analytics.

No external model or network call is made.
"""

from decimal import Decimal

import httpx

from ai_eval.adapters.http_adapter import collect_outputs
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.reporting.performance import build_performance_report
from ai_eval.reporting.performance_export import export_performance_csv
from ai_eval.runner.parallel import run_evaluations_concurrent
from tests.test_day6_performance import AS_OF, REGISTRY
from tests.test_http_connector import _client, _prompt, _settings


def _fake_app(request: httpx.Request) -> httpx.Response:
    """Answer correctly for one prompt and incorrectly for the other."""

    question = request.read().decode()
    answer = (
        "Python is a programming language."
        if "Python" in question
        else "I do not know."
    )
    return httpx.Response(
        200,
        json={
            "answer": answer,
            "provider": "vendor-a",
            "model": "shared-model",
            "usage": {"input_tokens": 1000, "output_tokens": 500},
        },
    )


def test_http_capture_through_costed_performance_report() -> None:
    collected = collect_outputs(
        [
            _prompt("What is Python?", "Python is a programming language."),
            _prompt("What is Rust?", "Rust is a programming language."),
        ],
        _settings(),
        _client(_fake_app),
    )
    assert not collected.errors

    records = run_evaluations_concurrent(
        [item.case for item in collected.captured],
        {"exact_match": evaluate_exact_match},
        max_workers=2,
    )
    for record, item in zip(records, collected.captured, strict=True):
        record.application_telemetry = item.application_telemetry

    enriched, report = build_performance_report(
        records, pricing_as_of=AS_OF, pricing=REGISTRY
    )

    assert report.quality.passed == 1
    assert report.quality.failed == 1
    assert report.quality.completed_pass_rate == 0.5
    assert report.latency.application.count == 2
    assert report.latency.application.p95_ms is not None
    assert report.latency.judge.count == 0
    assert report.costs.application.known_subtotal_usd == Decimal("0.012")
    assert report.costs.judges.requests == 0
    assert report.models[0].cost_per_request_usd == Decimal("0.006")
    assert all(record.application_telemetry.cost is None for record in records)
    assert all(record.application_telemetry.cost is not None for record in enriched)
    assert "What is Python?" not in export_performance_csv(report)
