"""Offline tests for token-cost estimates and coverage."""

from datetime import date
from decimal import Decimal

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import EvaluationResult, EvaluationStatus
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.cost import (
    attach_cost_estimates,
    build_cost_report,
    estimate_text_cost,
)
from ai_eval.telemetry.models import (
    ApplicationTelemetry,
    CostRecord,
    JudgeTelemetry,
    TokenUsage,
)
from ai_eval.telemetry.pricing import ModelPricing, PricingRegistry

_AS_OF = date(2026, 12, 1)


def test_estimate_uses_separate_input_and_output_rates() -> None:
    """The illustrative application usage costs $0.006."""

    cost = estimate_text_cost(
        TokenUsage(input_tokens=1000, output_tokens=500, total_tokens=9999),
        _price(),
    )

    assert cost is not None
    assert cost.amount_usd == Decimal("0.006")
    assert cost.source == "estimated"
    assert cost.pricing_version == "example-2026-01-01"
    assert estimate_text_cost(TokenUsage(total_tokens=1500), _price()) is None
    assert estimate_text_cost(None, _price()) is None


def test_zero_tokens_can_cost_zero() -> None:
    """A reported zero is a real cost, not a missing estimate."""

    cost = estimate_text_cost(TokenUsage(input_tokens=0, output_tokens=0), _price())

    assert cost is not None
    assert cost.amount_usd == Decimal(0)


def test_attach_preserves_reported_costs_and_original_records() -> None:
    """Copies gain estimates, and a provider-reported cost stays unchanged."""

    reported = CostRecord(amount_usd=Decimal("1.25"), source="provider_reported")
    original = _record(provider="demo-provider", cost=reported)
    untouched = _record()

    enriched = attach_cost_estimates(
        [original, untouched],
        _registry(),
        as_of=_AS_OF,
        default_application_provider="demo-provider",
    )

    assert original.application_telemetry is not None
    assert original.application_telemetry.cost == reported
    assert untouched.application_telemetry is not None
    assert untouched.application_telemetry.provider is None
    assert untouched.application_telemetry.cost is None
    assert enriched[0].application_telemetry is not None
    assert enriched[0].application_telemetry.cost == reported
    assert enriched[1].application_telemetry is not None
    assert enriched[1].application_telemetry.provider is None
    assert enriched[1].application_telemetry.cost is not None
    assert enriched[1].application_telemetry.cost.amount_usd == Decimal("0.006")


def test_missing_identity_or_price_leaves_the_estimate_unavailable() -> None:
    """A default provider is not used when the record already names one."""

    named = _record(provider="other-provider")
    no_model = _record(model_name=None)

    enriched = attach_cost_estimates(
        [named, no_model],
        _registry(),
        as_of=_AS_OF,
        default_application_provider="demo-provider",
    )

    assert enriched[0].application_telemetry is not None
    assert enriched[0].application_telemetry.cost is None
    assert enriched[1].application_telemetry is not None
    assert enriched[1].application_telemetry.cost is None


def test_cost_report_keeps_partial_coverage_visible() -> None:
    """A known subtotal is not presented as the cost of the whole run."""

    priced = attach_cost_estimates(
        [_record(provider="demo-provider")],
        _registry(),
        as_of=_AS_OF,
    )[0]
    missing = _record(model_name="unpriced-model")
    report = build_cost_report([priced, missing], as_of=_AS_OF)

    assert report.application.known_subtotal_usd == Decimal("0.006")
    assert report.application.priced_operations == 1
    assert report.application.requests == 2
    assert report.application.estimated == 1
    assert report.judges.requests == 0
    assert report.combined.known_subtotal_usd == Decimal("0.006")
    assert report.combined.complete_total_usd is None
    assert report.by_case[1].application.known_subtotal_usd is None
    assert report.by_model[0].role == "application"
    assert report.by_model[0].provider == "demo-provider"


def test_complete_total_includes_a_priced_judge_only() -> None:
    """Judge telemetry without a cost blocks the full total."""

    record = attach_cost_estimates(
        [_record(judge=True)],
        _registry(),
        as_of=_AS_OF,
        default_application_provider="demo-provider",
    )[0]
    complete = build_cost_report([record], as_of=_AS_OF)
    record.results[0].judge_telemetry = JudgeTelemetry(
        provider="demo-judge",
        model_name="demo-judge",
        usage=TokenUsage(total_tokens=10),
    )
    partial = build_cost_report([record], as_of=_AS_OF)

    assert complete.judges.known_subtotal_usd == Decimal("0.00028")
    assert complete.combined.complete_total_usd == Decimal("0.00628")
    assert complete.judges.estimated == 1
    assert partial.combined.complete_total_usd is None
    assert partial.combined.known_subtotal_usd == Decimal("0.006")


def _registry() -> PricingRegistry:
    """Return the two fictional rates used by the Day 5 examples."""

    return PricingRegistry(
        entries=[
            _price(),
            _price(
                provider="demo-judge",
                model_name="demo-judge",
                input_rate="1",
                output_rate="4",
            ),
        ]
    )


def _price(
    provider: str = "demo-provider",
    model_name: str = "demo-application",
    input_rate: str = "2",
    output_rate: str = "8",
) -> ModelPricing:
    """Return one fictional rate."""

    return ModelPricing(
        provider=provider,
        model_name=model_name,
        input_usd_per_1m_tokens=input_rate,
        output_usd_per_1m_tokens=output_rate,
        effective_from=date(2026, 1, 1),
        pricing_version="example-2026-01-01",
    )


def _record(
    provider: str | None = None,
    model_name: str | None = "demo-application",
    cost: CostRecord | None = None,
    judge: bool = False,
) -> CaseEvaluation:
    """Return one application record with optional judge telemetry."""

    results = [_judge_result()] if judge else []
    return CaseEvaluation(
        case=EvaluationCase(input="What is Python?", actual_output="A language."),
        application_telemetry=ApplicationTelemetry(
            provider=provider,
            model_name=model_name,
            usage=TokenUsage(input_tokens=1000, output_tokens=500),
            cost=cost,
        ),
        results=results,
    )


def _judge_result() -> EvaluationResult:
    """Return a judge result whose usage matches the example judge rate."""

    return EvaluationResult(
        metric="faithfulness",
        score=1,
        status=EvaluationStatus.PASSED,
        reason="Stored result.",
        judge_telemetry=JudgeTelemetry(
            provider="demo-judge",
            model_name="demo-judge",
            usage=TokenUsage(input_tokens=120, output_tokens=40),
        ),
    )
