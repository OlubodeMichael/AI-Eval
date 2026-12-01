"""Offline tests for attaching provider usage to a judge result."""

from ai_eval.evaluators.models import EvaluationResult, EvaluationStatus
from ai_eval.evaluators.usage_adapter import with_judge_usage
from ai_eval.telemetry.models import JudgeTelemetry


def test_with_judge_usage_stores_provider_counts_on_a_copy() -> None:
    """Usage from a judge payload is attached without changing the original."""

    original = _result()
    updated = with_judge_usage(
        original,
        {"usage": {"input_tokens": 400, "output_tokens": 120}},
        model_name="my-judge-model",
        provider="my-provider",
    )

    assert original.judge_telemetry is not None
    assert original.judge_telemetry.usage is None
    assert updated.judge_telemetry is not None
    assert updated.judge_telemetry.usage is not None
    assert updated.judge_telemetry.usage.input_tokens == 400
    assert updated.judge_telemetry.usage.output_tokens == 120
    assert updated.judge_telemetry.usage.total_tokens is None
    assert updated.judge_telemetry.model_name == "my-judge-model"
    assert updated.judge_telemetry.provider == "my-provider"
    assert updated.judge_telemetry.latency_ms == 25


def test_with_judge_usage_leaves_usage_unknown_without_metadata() -> None:
    """A judge response without usage does not get a text-length estimate."""

    answer = "A programming language."
    updated = with_judge_usage(
        _result(),
        {"answer": answer, "usage": {"input_tokens": "400"}},
        model_name="my-judge-model",
    )

    assert updated.judge_telemetry is not None
    assert updated.judge_telemetry.usage is None
    assert updated.judge_telemetry.model_name == "my-judge-model"
    assert updated.judge_telemetry.latency_ms == 25


def test_with_judge_usage_can_start_from_a_result_without_telemetry() -> None:
    """The helper creates judge telemetry only from the supplied payload."""

    result = EvaluationResult(
        metric="faithfulness",
        score=1,
        status=EvaluationStatus.PASSED,
        reason="Stored result.",
    )

    updated = with_judge_usage(
        result,
        {"token_usage": {"prompt_tokens": 3, "completion_tokens": 1}},
    )

    assert result.judge_telemetry is None
    assert updated.judge_telemetry is not None
    assert updated.judge_telemetry.usage is not None
    assert updated.judge_telemetry.usage.input_tokens == 3
    assert updated.judge_telemetry.usage.output_tokens == 1
    assert updated.judge_telemetry.model_name is None


def _result() -> EvaluationResult:
    """Return a judged result that already has latency."""

    return EvaluationResult(
        metric="faithfulness",
        score=1,
        status=EvaluationStatus.PASSED,
        reason="Stored result.",
        judge_telemetry=JudgeTelemetry(latency_ms=25),
    )
