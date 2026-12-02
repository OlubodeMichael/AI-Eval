from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.judge_usage import (
    UsageTrackingOpenAIModel,
    with_judge_model_usage,
)
from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)

ANSWER_RELEVANCY_METRIC = "answer_relevancy"
FAITHFULNESS_METRIC = "faithfulness"
DEFAULT_RELEVANCY_THRESHOLD = 0.7
DEFAULT_FAITHFULNESS_THRESHOLD = 0.7
JUDGE_MODEL = "gpt-4.1"
MISSING_SCORE_REASON = "DeepEval returned no evaluation score."
MISSING_REASON = "The judge did not provide an explanation."
MISSING_CONTEXT_REASON = "No retrieval context was provided."


def evaluate_answer_relevancy(
    case: EvaluationCase,
    threshold: float = DEFAULT_RELEVANCY_THRESHOLD,
) -> EvaluationResult:
    """Score whether the response addresses the original question."""

    try:
        model = UsageTrackingOpenAIModel(JUDGE_MODEL)
        metric = _measure_answer_relevancy(case, threshold, model)
        result = _result_from_metric(
            ANSWER_RELEVANCY_METRIC,
            metric.score,
            threshold,
            metric.reason,
        )
        return with_judge_model_usage(result, model)
    except Exception as exc:
        return _evaluation_error(ANSWER_RELEVANCY_METRIC, exc)


def _measure_answer_relevancy(
    case: EvaluationCase,
    threshold: float,
    model: UsageTrackingOpenAIModel,
) -> AnswerRelevancyMetric:
    """Run DeepEval's answer relevancy judge for one case."""

    test_case = LLMTestCase(
        input=case.input,
        actual_output=case.actual_output,
    )
    metric = AnswerRelevancyMetric(
        threshold=threshold,
        model=model,
        include_reason=True,
        async_mode=False,
        eval_mode="llm",
    )
    metric.measure(test_case)
    return metric


def evaluate_faithfulness(
    case: EvaluationCase,
    threshold: float = DEFAULT_FAITHFULNESS_THRESHOLD,
) -> EvaluationResult:
    """Evaluate whether an AI response is supported by its context."""

    context = _retrieval_context(case)
    if not context:
        return EvaluationResult(
            metric=FAITHFULNESS_METRIC,
            status=EvaluationStatus.SKIPPED,
            reason=MISSING_CONTEXT_REASON,
        )

    try:
        model = UsageTrackingOpenAIModel(JUDGE_MODEL)
        metric = _measure_faithfulness(case, context, threshold, model)
        result = _result_from_metric(
            FAITHFULNESS_METRIC,
            metric.score,
            threshold,
            metric.reason,
        )
        return with_judge_model_usage(result, model)
    except Exception as exc:
        return _evaluation_error(FAITHFULNESS_METRIC, exc)


def _retrieval_context(case: EvaluationCase) -> list[str]:
    """Keep only context passages that contain evidence."""

    return [
        passage.strip()
        for passage in case.context
        if passage.strip()
    ]


def _measure_faithfulness(
    case: EvaluationCase,
    context: list[str],
    threshold: float,
    model: UsageTrackingOpenAIModel,
) -> FaithfulnessMetric:
    """Run DeepEval's faithfulness judge for one case."""

    test_case = LLMTestCase(
        input=case.input,
        actual_output=case.actual_output,
        retrieval_context=context,
    )
    metric = FaithfulnessMetric(
        threshold=threshold,
        model=model,
        include_reason=True,
        async_mode=False,
        eval_mode="llm",
    )
    metric.measure(test_case)
    return metric


def _result_from_metric(
    metric_name: str,
    score: float | None,
    threshold: float,
    reason: str | None,
) -> EvaluationResult:
    """Convert a DeepEval score into an EvaluationResult."""

    if score is None:
        return EvaluationResult(
            metric=metric_name,
            status=EvaluationStatus.ERROR,
            reason=MISSING_SCORE_REASON,
        )

    status = (
        EvaluationStatus.PASSED
        if score >= threshold
        else EvaluationStatus.FAILED
    )
    return EvaluationResult(
        metric=metric_name,
        score=score,
        threshold=threshold,
        status=status,
        reason=reason or MISSING_REASON,
    )


def _evaluation_error(
    metric_name: str,
    exc: Exception,
) -> EvaluationResult:
    """Return a structured error without exposing judge credentials."""

    return EvaluationResult(
        metric=metric_name,
        status=EvaluationStatus.ERROR,
        reason=(
            f"DeepEval evaluation failed: "
            f"{type(exc).__name__}. "
            "Check the judge configuration and credentials."
        ),
    )
