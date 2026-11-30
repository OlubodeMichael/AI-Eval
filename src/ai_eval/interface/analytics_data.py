"""Derived analytics values for one evaluation run."""

from collections import defaultdict
from collections.abc import Sequence

from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.summary import EvaluationSummary
from ai_eval.runner.models import CaseEvaluation

OUTCOME_LABELS = (
    ("passed", "Passed"),
    ("failed", "Failed"),
    ("skipped", "Skipped"),
    ("errors", "Errors"),
)


def outcome_counts(summary: EvaluationSummary) -> dict[str, int]:
    """Return outcome labels and their real result counts."""

    return {
        label: int(summary[key])
        for key, label in OUTCOME_LABELS
    }


def metric_averages(
    records: Sequence[CaseEvaluation],
) -> list[tuple[str, float]]:
    """Average completed scores for each metric."""

    scores: dict[str, list[float]] = defaultdict(list)
    for record in records:
        for result in record.results:
            if result.score is None:
                continue
            scores[result.metric].append(result.score)
    return [
        (metric, round(sum(values) / len(values), 4))
        for metric, values in sorted(scores.items())
    ]


def result_rows(run: EvaluationRun) -> list[dict[str, str]]:
    """Flatten a run into table rows."""

    rows: list[dict[str, str]] = []
    for case_index, record in enumerate(run.records, start=1):
        for result in record.results:
            score = "" if result.score is None else str(result.score)
            rows.append(
                {
                    "Case": str(case_index),
                    "Input": record.case.input,
                    "Metric": result.metric,
                    "Score": score,
                    "Status": result.status.value,
                    "Reason": result.reason,
                }
            )
    return rows
