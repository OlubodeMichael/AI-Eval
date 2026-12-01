"""Offline tests for provider token parsing and usage summaries."""

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import EvaluationResult, EvaluationStatus
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.models import (
    ApplicationTelemetry,
    JudgeTelemetry,
    TokenUsage,
)
from ai_eval.telemetry.usage import (
    build_usage_report,
    resolved_total_tokens,
    usage_from_payload,
)


def test_usage_parser_accepts_common_provider_fields() -> None:
    """Input and prompt-style usage both become token counts."""

    native = usage_from_payload(
        {"usage": {"input_tokens": 120, "output_tokens": 40}}
    )
    prompt_style = usage_from_payload(
        {
            "token_usage": {
                "prompt_tokens": 120,
                "completion_tokens": 40,
                "total_tokens": 160,
            }
        }
    )

    assert native is not None
    assert native.input_tokens == 120
    assert native.output_tokens == 40
    assert native.total_tokens is None
    assert prompt_style is not None
    assert prompt_style.input_tokens == 120
    assert prompt_style.output_tokens == 40
    assert prompt_style.total_tokens == 160


def test_usage_parser_rejects_values_that_are_not_counts() -> None:
    """Booleans, strings, floats, and negatives are not token counts."""

    usage = usage_from_payload(
        {
            "usage": {
                "input_tokens": True,
                "output_tokens": "40",
                "total_tokens": 10.0,
            }
        }
    )
    negative = usage_from_payload(
        {"usage": {"input_tokens": -1, "output_tokens": 4}}
    )
    zero = usage_from_payload(
        {"usage": {"input_tokens": 0, "output_tokens": 0}}
    )

    assert usage is None
    assert negative is not None
    assert negative.input_tokens is None
    assert negative.output_tokens == 4
    assert zero is not None
    assert zero.input_tokens == 0
    assert usage_from_payload({"answer": "Python is a language."}) is None
    assert usage_from_payload({"usage": ["120"]}) is None


def test_resolved_total_uses_provider_total_before_components() -> None:
    """A reported total is kept, and a missing total is not invented."""

    reported = TokenUsage(input_tokens=1, output_tokens=1, total_tokens=5)
    derived = TokenUsage(input_tokens=120, output_tokens=40)
    partial = TokenUsage(input_tokens=120)
    zero = TokenUsage(total_tokens=0)

    assert resolved_total_tokens(reported) == 5
    assert resolved_total_tokens(derived) == 160
    assert resolved_total_tokens(partial) is None
    assert resolved_total_tokens(zero) == 0
    assert resolved_total_tokens(None) is None


def test_usage_report_keeps_application_and_judge_totals_separate() -> None:
    """Known tokens stay with the operation that reported them."""

    records = [
        _record("What is Python?", 120, 40, "sample-model", 400, 120),
        _record("What is Rust?", None, None, "sample-model", None, None),
        CaseEvaluation(
            case=EvaluationCase(input="Missing", actual_output="No telemetry."),
        ),
    ]

    report = build_usage_report(records)

    assert report.application.total_tokens == 160
    assert report.application.total_observations == 1
    assert report.application.requests == 3
    assert report.application.input_tokens == 120
    assert report.judges.total_tokens == 520
    assert report.judges.total_observations == 1
    assert report.judges.requests == 2


def test_usage_report_covers_models_and_cases_without_inventing_counts() -> None:
    """A known subtotal records how many operations contributed it."""

    records = [
        _record("What is Python?", 0, 0, "sample-model", 10, None),
        _record("What is Rust?", None, None, None, 3, 2),
    ]
    records[0].results[0].judge_telemetry = JudgeTelemetry(
        model_name="judge-model",
        usage=TokenUsage(input_tokens=10),
    )

    report = build_usage_report(records)
    application_model = report.by_model[0]
    judge_model = next(item for item in report.by_model if item.role == "judge")

    assert report.application.total_tokens == 0
    assert report.application.total_observations == 1
    assert application_model.model_name == "sample-model"
    assert application_model.usage.requests == 1
    assert judge_model.model_name == "judge-model"
    assert judge_model.usage.input_tokens == 13
    assert judge_model.usage.total_tokens == 5
    assert judge_model.usage.total_observations == 1
    assert report.by_case[0].input == "What is Python?"
    assert report.by_case[0].application.total_tokens == 0
    assert report.by_case[0].judges.total_tokens is None
    assert report.by_case[0].judges.input_tokens == 10
    assert report.by_case[1].judges.total_tokens == 5
    assert report.by_case[1].application.total_tokens is None


def _record(
    prompt: str,
    input_tokens: int | None,
    output_tokens: int | None,
    model_name: str | None,
    judge_input: int | None,
    judge_output: int | None,
) -> CaseEvaluation:
    """Build one case with optional application and judge usage."""

    application_usage = None
    if input_tokens is not None or output_tokens is not None:
        application_usage = TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
    judge_usage = None
    if judge_input is not None or judge_output is not None:
        judge_usage = TokenUsage(
            input_tokens=judge_input,
            output_tokens=judge_output,
        )
    return CaseEvaluation(
        case=EvaluationCase(input=prompt, actual_output="Stored answer."),
        application_telemetry=ApplicationTelemetry(
            model_name=model_name,
            usage=application_usage,
        ),
        results=[
            EvaluationResult(
                metric="faithfulness",
                score=1,
                status=EvaluationStatus.PASSED,
                reason="Stored result.",
                judge_telemetry=JudgeTelemetry(
                    model_name="judge-model",
                    usage=judge_usage,
                ),
            )
        ],
    )
