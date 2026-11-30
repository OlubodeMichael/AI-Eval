from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict

from ai_eval.benchmarking.runner import (
    COMPLETED_STATUSES,
    BenchmarkPrediction,
)
from ai_eval.evaluators.models import EvaluationStatus

AGREEMENT_PERCENT_DIGITS = 1
LATENCY_DIGITS = 3


class ModeBenchmarkSummary(TypedDict):
    """Agreement, coverage, errors, and latency for one judge mode."""

    total: int
    completed: int
    correct: int
    agreement_rate: float | None
    coverage: float
    false_passes: int
    false_failures: int
    average_latency_ms: float
    cost_usd: None


@dataclass(frozen=True)
class BenchmarkDisagreement:
    """A case where judges differ from each other or from the human label."""

    case_id: str
    human_label: Literal["passed", "failed"]
    decisions: tuple[tuple[str, str], ...]


def summarize_benchmark(
    predictions: Sequence[BenchmarkPrediction],
) -> dict[str, ModeBenchmarkSummary]:
    """Summarize judge performance against human labels."""

    grouped: dict[str, list[BenchmarkPrediction]] = defaultdict(list)
    for prediction in predictions:
        grouped[prediction.mode].append(prediction)

    return {
        mode: _summarize_mode(rows)
        for mode, rows in grouped.items()
    }


def find_disagreements(
    predictions: Sequence[BenchmarkPrediction],
) -> list[BenchmarkDisagreement]:
    """Find cases where completed judges disagree with a reference or each other."""

    grouped: dict[str, list[BenchmarkPrediction]] = defaultdict(list)
    for prediction in predictions:
        grouped[prediction.case_id].append(prediction)

    disagreements: list[BenchmarkDisagreement] = []
    for case_id, rows in grouped.items():
        disagreement = _disagreement_for_case(case_id, rows)
        if disagreement is not None:
            disagreements.append(disagreement)
    return disagreements


def _summarize_mode(
    rows: Sequence[BenchmarkPrediction],
) -> ModeBenchmarkSummary:
    """Calculate agreement and coverage for one judge mode."""

    total = len(rows)
    completed = [
        row for row in rows
        if row.status in COMPLETED_STATUSES
    ]
    correct = sum(row.matches_human is True for row in completed)
    agreement_rate = (
        _percent(correct, len(completed))
        if completed
        else None
    )

    return {
        "total": total,
        "completed": len(completed),
        "correct": correct,
        "agreement_rate": agreement_rate,
        "coverage": _percent(len(completed), total),
        "false_passes": _count_false_passes(completed),
        "false_failures": _count_false_failures(completed),
        "average_latency_ms": round(
            sum(row.latency_ms for row in rows) / total,
            LATENCY_DIGITS,
        ),
        "cost_usd": None,
    }


def _disagreement_for_case(
    case_id: str,
    rows: Sequence[BenchmarkPrediction],
) -> BenchmarkDisagreement | None:
    """Return a disagreement when completed decisions are not unanimous and correct."""

    completed = [
        row for row in rows
        if row.status in COMPLETED_STATUSES
    ]
    decisions = tuple(
        (row.mode, row.status.value)
        for row in completed
    )
    statuses = {status for _, status in decisions}
    disagrees_with_human = any(
        row.matches_human is False
        for row in completed
    )
    if len(statuses) <= 1 and not disagrees_with_human:
        return None

    return BenchmarkDisagreement(
        case_id=case_id,
        human_label=rows[0].human_label,
        decisions=decisions,
    )


def _count_false_passes(
    completed: Sequence[BenchmarkPrediction],
) -> int:
    """Count human failures that the judge passed."""

    return sum(
        row.status == EvaluationStatus.PASSED
        and row.human_label == "failed"
        for row in completed
    )


def _count_false_failures(
    completed: Sequence[BenchmarkPrediction],
) -> int:
    """Count human passes that the judge failed."""

    return sum(
        row.status == EvaluationStatus.FAILED
        and row.human_label == "passed"
        for row in completed
    )


def _percent(numerator: int, denominator: int) -> float:
    """Convert a count into a percentage rounded to one decimal place."""

    return round(numerator / denominator * 100, AGREEMENT_PERCENT_DIGITS)
