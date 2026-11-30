"""Metric choices shown in the local evaluation workspace."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deepeval_adapter import (
    evaluate_answer_relevancy,
    evaluate_faithfulness,
)
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.runner.engine import Evaluator

AvailabilityCheck = Callable[[Sequence[EvaluationCase]], bool]


@dataclass(frozen=True)
class MetricChoice:
    """A selectable evaluator and the evidence it requires."""

    key: str
    label: str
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


def has_context(cases: Sequence[EvaluationCase]) -> bool:
    """Return whether any case includes supporting evidence."""

    return any(
        any(passage.strip() for passage in case.context)
        for case in cases
    )


METRICS: tuple[MetricChoice, ...] = (
    MetricChoice(
        key="exact_match",
        label="Exact match",
        requirement="Add an expected output to use exact match.",
        evaluator=evaluate_exact_match,
        is_available=has_expected_output,
        selected_by_default=True,
    ),
    MetricChoice(
        key="answer_relevancy",
        label="Answer relevancy",
        requirement="A user input and response are enough for answer relevancy.",
        evaluator=evaluate_answer_relevancy,
        is_available=has_response,
        selected_by_default=False,
    ),
    MetricChoice(
        key="faithfulness",
        label="Faithfulness",
        requirement="Add supporting context to evaluate faithfulness.",
        evaluator=evaluate_faithfulness,
        is_available=has_context,
        selected_by_default=False,
    ),
)
