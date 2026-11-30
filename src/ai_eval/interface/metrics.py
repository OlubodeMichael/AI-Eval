"""Metric choices shown in the local evaluation workspace."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ai_eval.benchmarking.judges import (
    JudgeMetricName,
    evaluate_with_judge,
)
from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deepeval_adapter import (
    evaluate_answer_relevancy,
    evaluate_faithfulness,
)
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.evaluators.models import EvaluationResult
from ai_eval.runner.engine import Evaluator

AvailabilityCheck = Callable[[Sequence[EvaluationCase]], bool]


@dataclass(frozen=True)
class MetricChoice:
    """A selectable evaluator and the evidence it requires."""

    key: str
    label: str
    category: str
    requirement: str
    evaluator: Evaluator
    is_available: AvailabilityCheck
    selected_by_default: bool


def has_response(cases: Sequence[EvaluationCase]) -> bool:
    """Return whether there is at least one response to judge."""

    return bool(cases)


def has_expected_output(cases: Sequence[EvaluationCase]) -> bool:
    """Return whether any case can be checked for an exact match."""

    return any(case.expected_output for case in cases)


def jev_evaluator(
    metric_name: JudgeMetricName,
) -> Evaluator:
    """Return a Jev-only judge for one metric."""

    def evaluate(case: EvaluationCase) -> EvaluationResult:
        return evaluate_with_judge(case, metric_name, "system_one")

    return evaluate


METRICS: tuple[MetricChoice, ...] = (
    MetricChoice(
        key="exact_match",
        label="Exact match",
        category="Deterministic",
        requirement="Add an expected output to use exact match.",
        evaluator=evaluate_exact_match,
        is_available=has_expected_output,
        selected_by_default=True,
    ),
    MetricChoice(
        key="answer_relevancy",
        label="Answer relevancy",
        category="LLM",
        requirement="A user input and response are enough for answer relevancy.",
        evaluator=evaluate_answer_relevancy,
        is_available=has_response,
        selected_by_default=False,
    ),
    MetricChoice(
        key="faithfulness",
        label="Faithfulness",
        category="LLM",
        requirement="Cases without supporting context are skipped.",
        evaluator=evaluate_faithfulness,
        is_available=has_response,
        selected_by_default=False,
    ),
    MetricChoice(
        key="answer_relevancy_jev",
        label="Answer relevancy · Jev",
        category="Jev",
        requirement="A user input and response are enough for Jev relevancy.",
        evaluator=jev_evaluator("answer_relevancy"),
        is_available=has_response,
        selected_by_default=False,
    ),
    MetricChoice(
        key="faithfulness_jev",
        label="Faithfulness · Jev",
        category="Jev",
        requirement="Cases without supporting context are skipped.",
        evaluator=jev_evaluator("faithfulness"),
        is_available=has_response,
        selected_by_default=False,
    ),
)
