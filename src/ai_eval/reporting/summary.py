from collections.abc import Sequence
from typing import TypedDict

from ai_eval.evaluators.models import EvaluationStatus
from ai_eval.runner.models import CaseEvaluation


class EvaluationSummary(TypedDict):
    """Counts and pass rate for one evaluation run."""

    total_cases: int
    total_evaluations: int
    passed: int
    failed: int
    skipped: int
    errors: int
    pass_rate: float | None


def summarize_evaluations(
    records: Sequence[CaseEvaluation],
) -> EvaluationSummary:
    """Summarize results from an evaluation run."""

    counts = {
        status.value: 0
        for status in EvaluationStatus
    }

    for record in records:
        for result in record.results:
            counts[result.status.value] += 1

    completed = counts["passed"] + counts["failed"]
    pass_rate = (
        round(counts["passed"] / completed, 4)
        if completed > 0
        else None
    )

    return {
        "total_cases": len(records),
        "total_evaluations": sum(counts.values()),
        "passed": counts["passed"],
        "failed": counts["failed"],
        "skipped": counts["skipped"],
        "errors": counts["error"],
        "pass_rate": pass_rate,
    }
