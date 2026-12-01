"""Run synchronous metrics concurrently and retry only crashed executions.

FAILED is a quality result. ERROR means the metric execution crashed.
Retries are explicit and do not change PASSED, FAILED, or SKIPPED results.
"""

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import EvaluationResult, EvaluationStatus
from ai_eval.runner.engine import (
    EVALUATOR_FAILURE_REASON,
    MAX_WORKERS,
    MIN_WORKERS,
)
from ai_eval.runner.models import CaseEvaluation
from ai_eval.runner.preparation import prepare_evaluation_cases
from ai_eval.telemetry.models import JudgeTelemetry

logger = logging.getLogger(__name__)

Evaluator = Callable[[EvaluationCase], EvaluationResult]
ProgressCallback = Callable[[int, int], None]
_MISMATCH_REASON = (
    "The evaluator result did not match the requested metric."
)


def run_evaluations_concurrent(
    cases: Sequence[EvaluationCase],
    metrics: Mapping[str, Evaluator],
    *,
    max_workers: int = 1,
    judge_metrics: set[str] | None = None,
    on_progress: ProgressCallback | None = None,
) -> list[CaseEvaluation]:
    """Evaluate every case and metric, then restore the input order."""

    _require_workers(max_workers)
    records = prepare_evaluation_cases(list(cases))
    selected = list(metrics.items())
    if not records or not selected:
        return records
    rows = _run_pairs(
        records,
        selected,
        max_workers,
        set(judge_metrics or ()),
        on_progress,
    )
    for record, row in zip(records, rows, strict=True):
        record.results.extend(row)
    return records


def retry_errored_results(
    records: Sequence[CaseEvaluation],
    metrics: Mapping[str, Evaluator],
    *,
    max_workers: int = 1,
    judge_metrics: set[str] | None = None,
) -> list[CaseEvaluation]:
    """Return copies where only ERROR results with a known metric are rerun."""

    _require_workers(max_workers)
    copies = [record.model_copy(deep=True) for record in records]
    jobs = _error_jobs(copies, metrics)
    if not jobs:
        return copies
    replacements = _run_jobs(
        copies,
        jobs,
        metrics,
        max_workers,
        set(judge_metrics or ()),
    )
    for case_index, result_index, result in replacements:
        copies[case_index].results[result_index] = result
    return copies


def _run_pairs(
    records: Sequence[CaseEvaluation],
    selected: Sequence[tuple[str, Evaluator]],
    max_workers: int,
    judge_metrics: set[str],
    on_progress: ProgressCallback | None,
) -> list[list[EvaluationResult]]:
    """Run each case and metric pair with bounded threads."""

    ordered: list[list[EvaluationResult | None]] = [
        [None] * len(selected) for _ in records
    ]
    total = len(records) * len(selected)
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = _submit_pairs(
            executor,
            records,
            selected,
            judge_metrics,
        )
        for future in as_completed(futures):
            case_index, metric_index = futures[future]
            ordered[case_index][metric_index] = future.result()
            completed += 1
            if on_progress is not None:
                on_progress(completed, total)
    return [_finished_row(row) for row in ordered]


def _submit_pairs(
    executor: ThreadPoolExecutor,
    records: Sequence[CaseEvaluation],
    selected: Sequence[tuple[str, Evaluator]],
    judge_metrics: set[str],
) -> dict[Future[EvaluationResult], tuple[int, int]]:
    """Queue one task per case and registered metric."""

    futures: dict[Future[EvaluationResult], tuple[int, int]] = {}
    for case_index, record in enumerate(records):
        for metric_index, (name, evaluator) in enumerate(selected):
            future = executor.submit(
                _run_metric,
                record.case,
                name,
                evaluator,
                name in judge_metrics,
            )
            futures[future] = (case_index, metric_index)
    return futures


def _error_jobs(
    records: Sequence[CaseEvaluation],
    metrics: Mapping[str, Evaluator],
) -> list[tuple[int, int]]:
    """Return positions of ERROR results that have a registry callable."""

    jobs: list[tuple[int, int]] = []
    for case_index, record in enumerate(records):
        for result_index, result in enumerate(record.results):
            if result.status != EvaluationStatus.ERROR:
                continue
            if result.metric not in metrics:
                continue
            jobs.append((case_index, result_index))
    return jobs


def _run_jobs(
    records: Sequence[CaseEvaluation],
    jobs: Sequence[tuple[int, int]],
    metrics: Mapping[str, Evaluator],
    max_workers: int,
    judge_metrics: set[str],
) -> list[tuple[int, int, EvaluationResult]]:
    """Rerun the selected ERROR positions."""

    replacements: list[tuple[int, int, EvaluationResult]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures: dict[Future[EvaluationResult], tuple[int, int]] = {}
        for case_index, result_index in jobs:
            metric_name = records[case_index].results[result_index].metric
            future = executor.submit(
                _run_metric,
                records[case_index].case,
                metric_name,
                metrics[metric_name],
                metric_name in judge_metrics,
            )
            futures[future] = (case_index, result_index)
        for future in as_completed(futures):
            case_index, result_index = futures[future]
            replacements.append((case_index, result_index, future.result()))
    return replacements


def _run_metric(
    case: EvaluationCase,
    metric_name: str,
    evaluator: Evaluator,
    track_judge: bool,
) -> EvaluationResult:
    """Run one metric and hide provider exception text."""

    started = time.perf_counter()
    try:
        result = evaluator(case)
    except Exception as exc:  # noqa: BLE001
        _log_evaluator_failure(metric_name, exc)
        return _error_result(metric_name)
    if not isinstance(result, EvaluationResult):
        return _error_result(metric_name)
    if result.metric != metric_name:
        return _error_result(metric_name, _MISMATCH_REASON)
    if not track_judge:
        return result
    elapsed_ms = (time.perf_counter() - started) * 1000
    return _with_judge_latency(result, elapsed_ms)


def _with_judge_latency(
    result: EvaluationResult,
    latency_ms: float,
) -> EvaluationResult:
    """Record judge latency without replacing other judge fields."""

    current = result.judge_telemetry
    if current is None:
        telemetry = JudgeTelemetry(latency_ms=latency_ms)
    else:
        telemetry = current.model_copy(update={"latency_ms": latency_ms})
    return result.model_copy(update={"judge_telemetry": telemetry})


def _error_result(
    metric_name: str,
    reason: str = EVALUATOR_FAILURE_REASON,
) -> EvaluationResult:
    """Return an execution error labeled with the requested metric."""

    return EvaluationResult(
        metric=metric_name,
        status=EvaluationStatus.ERROR,
        reason=reason,
    )


def _finished_row(
    results: Sequence[EvaluationResult | None],
) -> list[EvaluationResult]:
    """Return a completed result row in registry order."""

    row = [result for result in results if result is not None]
    if len(row) != len(results):
        raise RuntimeError("An evaluation finished without a result.")
    return row


def _require_workers(max_workers: int) -> None:
    """Reject a worker count outside the supported range."""

    if not MIN_WORKERS <= max_workers <= MAX_WORKERS:
        raise ValueError("max_workers must be between 1 and 8.")


def _log_evaluator_failure(metric_name: str, exc: Exception) -> None:
    """Log the exception type without its message."""

    logger.warning(
        "Evaluator %s failed (%s).",
        metric_name,
        type(exc).__name__,
    )
