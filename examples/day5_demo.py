"""Print illustrative text-token costs. These rates are not invoices."""

from datetime import date
from pathlib import Path

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import EvaluationResult, EvaluationStatus
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.cost import attach_cost_estimates, build_cost_report
from ai_eval.telemetry.models import (
    ApplicationTelemetry,
    JudgeTelemetry,
    TokenUsage,
)
from ai_eval.telemetry.pricing import PricingRegistry

_ROOT = Path(__file__).resolve().parents[1]
_PRICING_PATH = _ROOT / "config" / "pricing.example.json"
_AS_OF = date(2026, 12, 1)


def main() -> None:
    """Estimate one application call and one judge call from the example list."""

    registry = PricingRegistry.model_validate_json(_PRICING_PATH.read_text())
    enriched = attach_cost_estimates(
        [_illustrative_record()],
        registry,
        as_of=_AS_OF,
        default_application_provider="demo-provider",
    )
    report = build_cost_report(enriched, as_of=_AS_OF)
    print(report.application.known_subtotal_usd)
    print(report.judges.known_subtotal_usd)
    print(report.combined.complete_total_usd)


def _illustrative_record() -> CaseEvaluation:
    """Return fictional usage that matches the example price list."""

    return CaseEvaluation(
        case=EvaluationCase(
            input="What is Python?",
            actual_output="A programming language.",
        ),
        application_telemetry=ApplicationTelemetry(
            model_name="demo-application",
            usage=TokenUsage(input_tokens=1000, output_tokens=500),
        ),
        results=[_judge_result()],
    )


def _judge_result() -> EvaluationResult:
    """Return one judge result with fictional provider usage."""

    return EvaluationResult(
        metric="faithfulness",
        score=1,
        status=EvaluationStatus.PASSED,
        reason="Illustrative judge result.",
        judge_telemetry=JudgeTelemetry(
            provider="demo-judge",
            model_name="demo-judge",
            usage=TokenUsage(input_tokens=120, output_tokens=40),
        ),
    )


if __name__ == "__main__":
    main()
