from typing import Literal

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

JudgeMode = Literal["llm", "hybrid", "system_one"]
JudgeMetricName = Literal["answer_relevancy", "faithfulness"]

DEFAULT_THRESHOLD = 0.7
JUDGE_MODEL = "gpt-4.1"
JEV_MODEL = "jev-latest"
MISSING_CONTEXT_REASON = "No retrieval context was provided."
MISSING_SCORE_REASON = "The judge returned no score."
MISSING_REASON = "The judge did not provide an explanation."
INVALID_THRESHOLD_REASON = "Threshold must be between 0 and 1."


def evaluate_with_judge(
    case: EvaluationCase,
    metric_name: JudgeMetricName,
    mode: JudgeMode,
    threshold: float = DEFAULT_THRESHOLD,
) -> EvaluationResult:
    """Evaluate one case with the selected DeepEval judge mode."""

    result_name = f"{metric_name}:{mode}"
    if not _is_valid_threshold(threshold):
        return _error_result(result_name, INVALID_THRESHOLD_REASON)

    context = _context_passages(case)
    if metric_name == "faithfulness" and not context:
        return EvaluationResult(
            metric=result_name,
            status=EvaluationStatus.SKIPPED,
            reason=MISSING_CONTEXT_REASON,
        )

    try:
        return _measure_with_judge(
            case,
            context,
            metric_name,
            mode,
            threshold,
            result_name,
        )
    except Exception as exc:
        return _error_result(
            result_name,
            (
                "DeepEval evaluation failed: "
                f"{type(exc).__name__}. "
                "Check the judge configuration and credentials."
            ),
        )


def _measure_with_judge(
    case: EvaluationCase,
    context: list[str],
    metric_name: JudgeMetricName,
    mode: JudgeMode,
    threshold: float,
    result_name: str,
) -> EvaluationResult:
    """Run one DeepEval metric and normalize its score."""

    test_case = _build_test_case(case, context, metric_name)
    model = UsageTrackingOpenAIModel(JUDGE_MODEL) if mode in ("llm", "hybrid") else None
    metric = _build_metric(metric_name, mode, threshold, model)
    metric.measure(test_case)
    result = _result_from_score(
        result_name,
        metric.score,
        threshold,
        metric.reason,
    )
    if model is None:
        # Jev does not expose token usage; leave it unknown.
        return result
    return with_judge_model_usage(result, model)


def _build_test_case(
    case: EvaluationCase,
    context: list[str],
    metric_name: JudgeMetricName,
) -> LLMTestCase:
    """Translate an evaluation case into DeepEval's test case."""

    test_case_data: dict[str, str | list[str]] = {
        "input": case.input,
        "actual_output": case.actual_output,
    }
    if metric_name == "faithfulness":
        test_case_data["retrieval_context"] = context
    return LLMTestCase(**test_case_data)


def _build_metric(
    metric_name: JudgeMetricName,
    mode: JudgeMode,
    threshold: float,
    model: UsageTrackingOpenAIModel | None = None,
) -> AnswerRelevancyMetric | FaithfulnessMetric:
    """Create a fresh metric configured for the selected judge."""

    metric_classes = {
        "answer_relevancy": AnswerRelevancyMetric,
        "faithfulness": FaithfulnessMetric,
    }
    metric_options: dict[str, str | float | bool] = {
        "threshold": threshold,
        "include_reason": True,
        "async_mode": False,
        "eval_mode": mode,
    }
    if mode in ("llm", "hybrid"):
        metric_options["model"] = model or JUDGE_MODEL
    if mode in ("hybrid", "system_one"):
        metric_options["system_one_model"] = JEV_MODEL
    return metric_classes[metric_name](**metric_options)


def _result_from_score(
    result_name: str,
    score: float | None,
    threshold: float,
    reason: str | None,
) -> EvaluationResult:
    """Convert a judge score into an EvaluationResult."""

    if score is None:
        return _error_result(result_name, MISSING_SCORE_REASON)

    status = (
        EvaluationStatus.PASSED
        if score >= threshold
        else EvaluationStatus.FAILED
    )
    return EvaluationResult(
        metric=result_name,
        score=score,
        threshold=threshold,
        status=status,
        reason=reason or MISSING_REASON,
    )


def _context_passages(case: EvaluationCase) -> list[str]:
    """Keep only context passages that contain evidence."""

    return [
        passage.strip()
        for passage in case.context
        if passage.strip()
    ]


def _is_valid_threshold(threshold: float) -> bool:
    """Return whether a threshold can be stored on a result."""

    return 0 <= threshold <= 1


def _error_result(metric: str, reason: str) -> EvaluationResult:
    """Return an error result without a score."""

    return EvaluationResult(
        metric=metric,
        status=EvaluationStatus.ERROR,
        reason=reason,
    )
