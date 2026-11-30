from collections.abc import Callable, Sequence
from pathlib import Path

from ai_eval.datasets.loader import load_dataset
from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)
from ai_eval.runner.models import CaseEvaluation
from ai_eval.runner.preparation import prepare_evaluation_cases

Evaluator = Callable[[EvaluationCase], EvaluationResult]
EVALUATOR_FAILURE_REASON = (
    "The evaluator failed unexpectedly. "
    "Check its configuration and try again."
)


def run_evaluations(
    cases: list[EvaluationCase],
    evaluators: Sequence[Evaluator],
) -> list[CaseEvaluation]:
    """Run each evaluator against each evaluation case."""

    records = prepare_evaluation_cases(cases)

    for record in records:
        for evaluator in evaluators:
            record.results.append(
                _run_evaluator(record.case, evaluator)
            )

    return records


def run_dataset(
    path: str | Path,
    evaluators: Sequence[Evaluator],
) -> list[CaseEvaluation]:
    """Load a dataset and execute its evaluations."""

    cases = load_dataset(path)
    return run_evaluations(cases, evaluators)


def _run_evaluator(
    case: EvaluationCase,
    evaluator: Evaluator,
) -> EvaluationResult:
    """Run one evaluator and isolate unexpected failures."""

    try:
        result = evaluator(case)
        if not isinstance(result, EvaluationResult):
            raise TypeError(
                "Evaluator must return an EvaluationResult."
            )
        return result
    except Exception:
        return _evaluator_error(evaluator)


def _evaluator_error(evaluator: Evaluator) -> EvaluationResult:
    """Record a failure without exposing the raw exception."""

    return EvaluationResult(
        metric=_evaluator_metric_name(evaluator),
        status=EvaluationStatus.ERROR,
        reason=EVALUATOR_FAILURE_REASON,
    )


def _evaluator_metric_name(evaluator: Evaluator) -> str:
    """Use the evaluator function name as the failed metric name."""

    name = getattr(evaluator, "__name__", "")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return "evaluator"
