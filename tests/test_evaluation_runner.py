import json
import threading
import time
from pathlib import Path

import pytest

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)
from ai_eval.runner.engine import Evaluator, run_dataset, run_evaluations


def evaluate_contains_python(
    case: EvaluationCase,
) -> EvaluationResult:
    """A simple rule evaluator for testing the runner."""

    passed = "python" in case.actual_output.lower()

    return EvaluationResult(
        metric="contains_python",
        score=1.0 if passed else 0.0,
        threshold=1.0,
        status=(
            EvaluationStatus.PASSED
            if passed
            else EvaluationStatus.FAILED
        ),
        reason=(
            "Response contains Python."
            if passed
            else "Response does not contain Python."
        ),
    )


def test_runner_with_multiple_evaluators() -> None:
    """Each case should receive one result per selected evaluator."""

    cases = [
        EvaluationCase(
            input="What is Python?",
            actual_output="Python is a programming language.",
            expected_output="Python is a programming language.",
        ),
        EvaluationCase(
            input="What is FastAPI?",
            actual_output="FastAPI is a web framework.",
            expected_output="FastAPI is a Python framework.",
        ),
    ]

    records = run_evaluations(
        cases,
        [evaluate_exact_match, evaluate_contains_python],
    )

    assert len(records) == 2
    assert [result.metric for result in records[0].results] == [
        "exact_match",
        "contains_python",
    ]
    assert records[0].results[0].status == EvaluationStatus.PASSED
    assert records[0].results[1].status == EvaluationStatus.PASSED
    assert records[1].results[0].status == EvaluationStatus.FAILED
    assert records[1].results[1].status == EvaluationStatus.FAILED


def test_runner_with_missing_expected_output() -> None:
    """A missing reference should be stored as a skipped result."""

    cases = [
        EvaluationCase(
            input="What is Python?",
            actual_output="Python is a programming language.",
        ),
    ]

    records = run_evaluations(cases, [evaluate_exact_match])

    assert records[0].results[0].status == EvaluationStatus.SKIPPED
    assert records[0].results[0].score is None


def test_run_dataset(tmp_path: Path) -> None:
    """A dataset file should be loaded and evaluated in one call."""

    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text(
        json.dumps([
            {
                "input": "What is Python?",
                "actual_output": "Python is a programming language.",
                "expected_output": "Python is a programming language.",
            },
            {
                "input": "What is Java?",
                "actual_output": "Java is a programming language.",
                "expected_output": "Java is a programming language.",
            },
        ]),
        encoding="utf-8",
    )

    records = run_dataset(
        dataset_file,
        [evaluate_exact_match, evaluate_contains_python],
    )

    assert len(records) == 2
    assert records[0].results[0].status == EvaluationStatus.PASSED
    assert records[0].results[1].status == EvaluationStatus.PASSED
    assert records[1].results[0].status == EvaluationStatus.PASSED
    assert records[1].results[1].status == EvaluationStatus.FAILED


def test_concurrent_run_preserves_metric_order() -> None:
    """Later tasks may finish first without changing result order."""

    cases = [_python_case(), _python_case()]
    records = run_evaluations(
        cases,
        [_slow_metric("second", 0.05), _slow_metric("first", 0.01)],
        max_workers=2,
    )

    assert [result.metric for result in records[0].results] == [
        "second",
        "first",
    ]
    assert [result.metric for result in records[1].results] == [
        "second",
        "first",
    ]


def test_progress_reports_each_completion() -> None:
    """Progress advances once per evaluation on the calling thread."""

    progress: list[tuple[int, int]] = []
    run_evaluations(
        [_python_case(), _python_case()],
        [evaluate_exact_match, evaluate_contains_python],
        max_workers=2,
        on_progress=lambda completed, total: progress.append((completed, total)),
    )

    assert progress == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_workers_overlap() -> None:
    """More than one evaluation is in flight when workers allow it."""

    state = {"current": 0, "peak": 0}
    lock = threading.Lock()

    def blocking(case: EvaluationCase) -> EvaluationResult:
        return _track_overlap(case, state, lock)

    run_evaluations(
        [_python_case(), _python_case()],
        [blocking, blocking],
        max_workers=2,
    )

    assert state["peak"] >= 2


def test_max_workers_rejects_out_of_range() -> None:
    """Worker counts stay inside the supported bound."""

    with pytest.raises(ValueError, match="between 1 and 8"):
        run_evaluations([_python_case()], [evaluate_exact_match], max_workers=0)
    with pytest.raises(ValueError, match="between 1 and 8"):
        run_evaluations([_python_case()], [evaluate_exact_match], max_workers=9)


def _python_case() -> EvaluationCase:
    """Return one case the deterministic checks can score."""

    return EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
        expected_output="Python is a programming language.",
    )


def _slow_metric(metric: str, delay: float) -> Evaluator:
    """Return a passing evaluator that waits before finishing."""

    def evaluate(case: EvaluationCase) -> EvaluationResult:
        time.sleep(delay)
        return EvaluationResult(
            metric=metric,
            score=1.0,
            status=EvaluationStatus.PASSED,
            reason=case.input,
        )

    evaluate.__name__ = metric
    return evaluate


def _track_overlap(
    case: EvaluationCase,
    state: dict[str, int],
    lock: threading.Lock,
) -> EvaluationResult:
    """Record how many evaluations are active at once."""

    with lock:
        state["current"] += 1
        state["peak"] = max(state["peak"], state["current"])
    time.sleep(0.15)
    with lock:
        state["current"] -= 1
    return EvaluationResult(
        metric="overlap",
        score=1.0,
        status=EvaluationStatus.PASSED,
        reason=case.input,
    )
