from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from ai_eval.benchmarking.judges import (
    JudgeMode,
    evaluate_with_judge,
)
from ai_eval.benchmarking.models import BenchmarkExample
from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)

JudgeFunction = Callable[..., EvaluationResult]
COMPLETED_STATUSES = {
    EvaluationStatus.PASSED,
    EvaluationStatus.FAILED,
}
JUDGE_FAILURE_REASON = (
    "The judge failed unexpectedly. "
    "Check its configuration and try again."
)


@dataclass(frozen=True)
class BenchmarkPrediction:
    """A judge's decision for one benchmark example."""

    case_id: str
    mode: JudgeMode
    human_label: Literal["passed", "failed"]
    status: EvaluationStatus
    score: float | None
    latency_ms: float
    reason: str

    @property
    def matches_human(self) -> bool | None:
        """Compare a completed decision with its human label."""

        if self.status not in COMPLETED_STATUSES:
            return None
        return self.status.value == self.human_label


def run_benchmark(
    examples: Sequence[BenchmarkExample],
    modes: Sequence[JudgeMode],
    judge: JudgeFunction = evaluate_with_judge,
) -> list[BenchmarkPrediction]:
    """Evaluate every example with each selected judge."""

    _require_unique_modes(modes)
    return [
        _predict(example, mode, judge)
        for example in examples
        for mode in modes
    ]


def _require_unique_modes(modes: Sequence[JudgeMode]) -> None:
    """Reject a benchmark run that repeats a judge mode."""

    if len(modes) != len(set(modes)):
        raise ValueError("Judge modes must be unique.")


def _predict(
    example: BenchmarkExample,
    mode: JudgeMode,
    judge: JudgeFunction,
) -> BenchmarkPrediction:
    """Time one judge call and keep its decision with the human label."""

    start = perf_counter()
    result = _run_judge(example, mode, judge)
    latency_ms = (perf_counter() - start) * 1000
    return BenchmarkPrediction(
        case_id=example.case_id,
        mode=mode,
        human_label=example.human_label,
        status=result.status,
        score=result.score,
        latency_ms=latency_ms,
        reason=result.reason,
    )


def _run_judge(
    example: BenchmarkExample,
    mode: JudgeMode,
    judge: JudgeFunction,
) -> EvaluationResult:
    """Run one judge and convert an unexpected failure into an error."""

    try:
        result = judge(
            case=example.case,
            metric_name=example.metric,
            mode=mode,
        )
        if not isinstance(result, EvaluationResult):
            raise TypeError("Judge must return an EvaluationResult.")
        return result
    except Exception:
        return EvaluationResult(
            metric=f"{example.metric}:{mode}",
            status=EvaluationStatus.ERROR,
            reason=JUDGE_FAILURE_REASON,
        )
