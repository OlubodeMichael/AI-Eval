from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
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
ProgressCallback = Callable[[int, int], None]
MIN_WORKERS = 1
MAX_WORKERS = 8
EVALUATOR_FAILURE_REASON = (
    "The evaluator failed unexpectedly. "
    "Check its configuration and try again."
)


def run_evaluations(
    cases: list[EvaluationCase],
    evaluators: Sequence[Evaluator],
    *,
    max_workers: int = 1,
    on_progress: ProgressCallback | None = None,
) -> list[CaseEvaluation]:
    """Execute evaluations with bounded concurrency."""

    _require_workers(max_workers)
    records = prepare_evaluation_cases(cases)
    selected = list(evaluators)
    total = len(records) * len(selected)
    if total == 0:
        return records
    ordered = _collect_results(records, selected, max_workers, on_progress)
    for record, results in zip(records, ordered, strict=True):
        record.results.extend(results)
    return records


def run_dataset(
    path: str | Path,
    evaluators: Sequence[Evaluator],
) -> list[CaseEvaluation]:
    """Load a dataset and execute its evaluations."""

    cases = load_dataset(path)
    return run_evaluations(cases, evaluators)


def run_evaluator(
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
    except Exception:  # noqa: BLE001
        return _evaluator_error(evaluator)


def _evaluator_error(evaluator: Evaluator) -> EvaluationResult:
    """Record a failure without exposing the raw exception."""

    return EvaluationResult(
        metric=_evaluator_metric_name(evaluator),
        status=EvaluationStatus.ERROR,
        reason=EVALUATOR_FAILURE_REASON,
    )


def _require_workers(max_workers: int) -> None:
    """Reject a worker count outside the supported range."""

    if not MIN_WORKERS <= max_workers <= MAX_WORKERS:
        raise ValueError("max_workers must be between 1 and 8.")


def _collect_results(
    records: Sequence[CaseEvaluation],
    evaluators: Sequence[Evaluator],
    max_workers: int,
    on_progress: ProgressCallback | None,
) -> list[list[EvaluationResult]]:
    """Run every case and metric, then restore the original order."""

    ordered: list[list[EvaluationResult | None]] = [
        [None] * len(evaluators) for _ in records
    ]
    total = len(records) * len(evaluators)
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = _submit_evaluations(executor, records, evaluators)
        for future in as_completed(futures):
            case_index, metric_index = futures[future]
            ordered[case_index][metric_index] = future.result()
            completed += 1
            if on_progress is not None:
                on_progress(completed, total)
    return [_require_row(row) for row in ordered]


def _submit_evaluations(
    executor: ThreadPoolExecutor,
    records: Sequence[CaseEvaluation],
    evaluators: Sequence[Evaluator],
) -> dict[Future[EvaluationResult], tuple[int, int]]:
    """Queue one task per case and metric."""

    futures: dict[Future[EvaluationResult], tuple[int, int]] = {}
    for case_index, record in enumerate(records):
        for metric_index, evaluator in enumerate(evaluators):
            future = executor.submit(run_evaluator, record.case, evaluator)
            futures[future] = (case_index, metric_index)
    return futures


def _require_row(
    results: Sequence[EvaluationResult | None],
) -> list[EvaluationResult]:
    """Return a finished result row."""

    row = [result for result in results if result is not None]
    if len(row) != len(results):
        raise RuntimeError("An evaluation finished without a result.")
    return row


def _evaluator_metric_name(evaluator: Evaluator) -> str:
    """Use the evaluator function name as the failed metric name."""

    name = getattr(evaluator, "__name__", "")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return "evaluator"
