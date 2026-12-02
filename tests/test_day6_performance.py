"""Offline tests for the Day 6 unified performance report."""

from datetime import date
from decimal import Decimal

import pytest

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import EvaluationResult, EvaluationStatus
from ai_eval.reporting.performance import build_performance_report
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.models import (
    ApplicationTelemetry,
    CostRecord,
    JudgeTelemetry,
    TokenUsage,
)
from ai_eval.telemetry.pricing import ModelPricing, PricingRegistry

AS_OF = date(2026, 12, 1)


def _price(provider: str, model: str, rate_in: str, rate_out: str) -> ModelPricing:
    return ModelPricing(
        provider=provider,
        model_name=model,
        input_usd_per_1m_tokens=Decimal(rate_in),
        output_usd_per_1m_tokens=Decimal(rate_out),
        effective_from=date(2026, 1, 1),
        pricing_version="test",
    )


REGISTRY = PricingRegistry(entries=[
    _price("vendor-a", "shared-model", "2", "8"),
    _price("vendor-b", "shared-model", "1", "2"),
    _price("judge-co", "judge-model", "1", "4"),
])


def _result(
    metric: str,
    status: EvaluationStatus,
    score: float | None = None,
    judge: JudgeTelemetry | None = None,
) -> EvaluationResult:
    return EvaluationResult(
        metric=metric,
        status=status,
        score=score,
        reason="test",
        judge_telemetry=judge,
    )


def _record(
    provider: str | None = "vendor-a",
    model: str | None = "shared-model",
    latency: float | None = 100.0,
    usage: TokenUsage | None = None,
    results: list[EvaluationResult] | None = None,
    telemetry: bool = True,
) -> CaseEvaluation:
    app = None
    if telemetry:
        app = ApplicationTelemetry(
            source="http_api",
            provider=provider,
            model_name=model,
            latency_ms=latency,
            usage=usage,
        )
    return CaseEvaluation(
        case=EvaluationCase(input="secret prompt", actual_output="secret answer"),
        application_telemetry=app,
        results=results or [_result("exact_match", EvaluationStatus.PASSED, 1.0)],
    )


FULL = TokenUsage(input_tokens=1000, output_tokens=500)


def test_records_are_not_modified_and_copies_carry_estimates() -> None:
    records = [_record(usage=FULL)]
    before = records[0].model_dump()

    enriched, report = build_performance_report(
        records, pricing_as_of=AS_OF, pricing=REGISTRY
    )

    assert records[0].model_dump() == before
    assert records[0].application_telemetry.cost is None
    assert enriched[0].application_telemetry.cost.amount_usd == Decimal("0.006")
    assert enriched[0] is not records[0]
    assert report.pricing_applied is True


def test_same_model_name_from_two_vendors_is_priced_separately() -> None:
    records = [
        _record(provider="vendor-a", usage=FULL),
        _record(provider="vendor-b", usage=FULL),
        _record(provider="vendor-c", usage=FULL),
    ]

    _enriched, report = build_performance_report(
        records, pricing_as_of=AS_OF, pricing=REGISTRY
    )

    by_provider = {item.provider: item for item in report.models}
    assert by_provider["vendor-a"].cost_per_request_usd == Decimal("0.006")
    assert by_provider["vendor-b"].cost_per_request_usd == Decimal("0.002")
    assert by_provider["vendor-c"].cost_per_request_usd is None
    assert by_provider["vendor-c"].cost.known_subtotal_usd is None
    assert report.costs.application.known_subtotal_usd == Decimal("0.008")
    assert report.costs.combined.complete_total_usd is None


def test_application_and_judge_latency_and_cost_stay_separate() -> None:
    judge = JudgeTelemetry(
        provider="judge-co",
        model_name="judge-model",
        latency_ms=900.0,
        usage=TokenUsage(input_tokens=100, output_tokens=50),
    )
    records = [_record(
        usage=FULL,
        latency=100.0,
        results=[_result("faithfulness", EvaluationStatus.PASSED, 0.9, judge)],
    )]

    _enriched, report = build_performance_report(
        records, pricing_as_of=AS_OF, pricing=REGISTRY
    )

    assert report.latency.application.avg_ms == 100.0
    assert report.latency.judge.avg_ms == 900.0
    assert report.costs.application.known_subtotal_usd == Decimal("0.006")
    assert report.costs.judges.known_subtotal_usd == Decimal("0.0003")
    assert report.costs.combined.complete_total_usd == Decimal("0.0063")
    assert report.models[0].latency.avg_ms == 100.0
    assert any("not total evaluation spend" in w for w in report.coverage_warnings)


def test_missing_values_stay_none_not_zero() -> None:
    records = [
        _record(latency=None, usage=TokenUsage(total_tokens=40)),
        _record(telemetry=False),
    ]

    _enriched, report = build_performance_report(
        records, pricing_as_of=AS_OF, pricing=REGISTRY
    )

    assert report.latency.application.avg_ms is None
    assert report.latency.application.p95_ms is None
    assert report.costs.application.known_subtotal_usd is None
    assert report.costs.combined.complete_total_usd is None
    for item in report.models:
        assert item.avg_input_tokens is None
        assert item.avg_output_tokens is None
        assert item.cost_per_request_usd is None
    warnings = " ".join(report.coverage_warnings)
    assert "2 of 2 application requests have no recorded application latency" in warnings
    assert "no complete input/output token usage" in warnings


def test_partial_token_coverage_hides_the_group_average() -> None:
    records = [_record(usage=FULL), _record(usage=None)]

    _enriched, report = build_performance_report(records)

    assert report.models[0].requests == 2
    assert report.models[0].avg_input_tokens is None
    assert report.usage.application.input_tokens == 1000


def test_skipped_and_error_results_are_not_failures() -> None:
    records = [_record(results=[
        _result("exact_match", EvaluationStatus.PASSED, 1.0),
        _result("faithfulness", EvaluationStatus.SKIPPED),
        _result("answer_relevancy", EvaluationStatus.ERROR),
    ])]

    _enriched, report = build_performance_report(records)

    assert report.quality.completed == 1
    assert report.quality.failed == 0
    assert report.quality.completed_pass_rate == 1.0
    by_metric = {item.metric: item for item in report.quality_by_metric}
    assert by_metric["faithfulness"].pass_rate is None
    assert by_metric["answer_relevancy"].pass_rate is None
    assert by_metric["answer_relevancy"].errors == 1


def test_quality_is_compared_per_metric_not_averaged() -> None:
    records = [
        _record(provider="vendor-a", results=[
            _result("exact_match", EvaluationStatus.FAILED, 0.0),
            _result("faithfulness", EvaluationStatus.PASSED, 1.0),
        ]),
        _record(provider="vendor-b", results=[
            _result("exact_match", EvaluationStatus.PASSED, 1.0),
        ]),
    ]

    _enriched, report = build_performance_report(records)

    rows = {(item.metric, item.provider): item for item in report.quality_by_metric}
    assert rows[("exact_match", "vendor-a")].pass_rate == 0.0
    assert rows[("faithfulness", "vendor-a")].pass_rate == 1.0
    assert rows[("exact_match", "vendor-b")].pass_rate == 1.0
    assert ("faithfulness", "vendor-b") not in rows
    assert report.metrics() == ["exact_match", "faithfulness"]


def test_provider_reported_cost_is_kept_without_pricing() -> None:
    record = _record(usage=FULL)
    record.application_telemetry.cost = CostRecord(
        amount_usd=Decimal("0.5"), source="provider_reported"
    )

    _enriched, report = build_performance_report([record])

    assert report.pricing_applied is False
    assert report.costs.application.known_subtotal_usd == Decimal("0.5")
    assert report.costs.application.provider_reported == 1
    assert any("No pricing registry" in w for w in report.coverage_warnings)


def test_pricing_requires_a_date() -> None:
    with pytest.raises(ValueError, match="pricing_as_of"):
        build_performance_report([_record()], pricing=REGISTRY)


def test_empty_run() -> None:
    _enriched, report = build_performance_report([])

    assert report.quality.completed_pass_rate is None
    assert report.models == []
    assert report.coverage_warnings == ["No records to summarize."]
