"""Offline tests for concurrent evaluation, retry, and latency summaries."""

import threading
import time

import pytest

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)
from ai_eval.runner.models import CaseEvaluation
from ai_eval.runner.parallel import (
    retry_errored_results,
    run_evaluations_concurrent,
)
from ai_eval.telemetry.latency import build_latency_report
from ai_eval.telemetry.models import ApplicationTelemetry, JudgeTelemetry


def _case(prompt: str, answer: str, expected: str | None = None) -> EvaluationCase:
    return EvaluationCase(
        input=prompt,
        actual_output=answer,
        expected_output=expected,
    )


def _result(
    metric: str,
    status: EvaluationStatus,
    score: float | None = None,
) -> EvaluationResult:
    return EvaluationResult(
        metric=metric,
        score=score,
        status=status,
        reason="Stored result.",
    )


def test_latency_report_keeps_application_and_judge_apart() -> None:
    """Missing samples stay unavailable and the two series are not added."""

    records = [
        CaseEvaluation(
            case=_case("one", "alpha", "alpha"),
            application_telemetry=ApplicationTelemetry(latency_ms=10),
            results=[
                _result("answer_relevancy", EvaluationStatus.PASSED, 1).model_copy(
                    update={"judge_telemetry": JudgeTelemetry(latency_ms=100)}
                )
            ],
        ),
        CaseEvaluation(
            case=_case("two", "beta"),
            application_telemetry=ApplicationTelemetry(latency_ms=None),
            results=[_result("exact_match", EvaluationStatus.SKIPPED)],
        ),
        CaseEvaluation(
            case=_case("three", "gamma", "gamma"),
            application_telemetry=ApplicationTelemetry(latency_ms=30),
            results=[
                _result("answer_relevancy", EvaluationStatus.FAILED, 0).model_copy(
                    update={"judge_telemetry": JudgeTelemetry(latency_ms=300)}
                )
            ],
        ),
    ]

    report = build_latency_report(records)

    assert report.application.count == 2
    assert report.application.avg_ms == pytest.approx(20)
    assert report.application.p50_ms == pytest.approx(20)
    assert report.application.p95_ms == pytest.approx(29)
    assert report.judge.count == 2
    assert report.judge.avg_ms == pytest.approx(200)
    assert report.judge.p50_ms == pytest.approx(200)
    assert report.judge.p95_ms == pytest.approx(290)
    assert report.application.avg_ms != report.judge.avg_ms


def test_empty_latency_report_is_unavailable() -> None:
    """No measurements produce empty summaries rather than zeros."""

    report = build_latency_report([])

    assert report.application.count == 0
    assert report.application.avg_ms is None
    assert report.application.p50_ms is None
    assert report.application.p95_ms is None
    assert report.judge.avg_ms is None
    assert report.judge.p95_ms is None


def test_percentile_uses_linear_interpolation() -> None:
    """P50 and P95 are interpolated between observed ranks."""

    record = CaseEvaluation(
        case=_case("batch", "answer"),
        application_telemetry=ApplicationTelemetry(latency_ms=10),
        results=[],
    )
    samples = (10.0, 20.0, 30.0, 40.0)
    records = [
        record.model_copy(
            update={
                "application_telemetry": ApplicationTelemetry(latency_ms=value)
            }
        )
        for value in samples
    ]

    summary = build_latency_report(records).application

    assert summary.avg_ms == pytest.approx(25)
    assert summary.p50_ms == pytest.approx(25)
    assert summary.p95_ms == pytest.approx(38.5)


def test_concurrent_runner_preserves_order_and_bounds_workers() -> None:
    """Results follow registry order even when a later metric finishes first."""

    state = {"current": 0, "peak": 0}
    lock = threading.Lock()

    def slow_exact(case: EvaluationCase) -> EvaluationResult:
        with lock:
            state["current"] += 1
            state["peak"] = max(state["peak"], state["current"])
        time.sleep(0.05)
        with lock:
            state["current"] -= 1
        return evaluate_exact_match(case)

    def fast_label(case: EvaluationCase) -> EvaluationResult:
        return EvaluationResult(
            metric="label",
            score=1,
            status=EvaluationStatus.PASSED,
            reason=case.input,
        )

    cases = [
        _case("first", "yes", "yes"),
        _case("second", "no", "yes"),
    ]
    caller = threading.get_ident()
    progress: list[tuple[int, int]] = []

    def on_progress(done: int, total: int) -> None:
        assert threading.get_ident() == caller
        progress.append((done, total))

    records = run_evaluations_concurrent(
        cases,
        {"exact_match": slow_exact, "label": fast_label},
        max_workers=2,
        judge_metrics={"label"},
        on_progress=on_progress,
    )

    assert state["peak"] <= 2
    assert progress == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert [record.case.input for record in records] == ["first", "second"]
    assert [result.metric for result in records[0].results] == [
        "exact_match",
        "label",
    ]
    assert records[0].results[0].status == EvaluationStatus.PASSED
    assert records[1].results[0].status == EvaluationStatus.FAILED
    assert records[0].results[0].judge_telemetry is None
    assert records[0].results[1].judge_telemetry is not None
    assert records[0].results[1].judge_telemetry.latency_ms is not None


def test_metric_mismatch_and_exceptions_stay_safe() -> None:
    """A mislabeled or crashed metric becomes ERROR without the exception text."""

    def mismatched(_case: EvaluationCase) -> EvaluationResult:
        return EvaluationResult(
            metric="other-metric",
            score=1,
            status=EvaluationStatus.PASSED,
            reason="Wrong label.",
        )

    def crashed(_case: EvaluationCase) -> EvaluationResult:
        raise RuntimeError("sk-secret-token")

    records = run_evaluations_concurrent(
        [_case("prompt", "answer", "answer")],
        {"answer_relevancy": mismatched, "faithfulness": crashed},
        max_workers=2,
        judge_metrics={"answer_relevancy", "faithfulness"},
    )

    assert [result.metric for result in records[0].results] == [
        "answer_relevancy",
        "faithfulness",
    ]
    assert all(
        result.status == EvaluationStatus.ERROR
        for result in records[0].results
    )
    assert "sk-secret-token" not in records[0].results[1].reason
    assert "other-metric" not in records[0].results[0].reason


def test_retry_reruns_only_errors_and_preserves_originals() -> None:
    """FAILED stays failed, and the caller's records are not mutated."""

    calls = {"count": 0}

    def relevancy(case: EvaluationCase) -> EvaluationResult:
        calls["count"] += 1
        return EvaluationResult(
            metric="answer_relevancy",
            score=1,
            status=EvaluationStatus.PASSED,
            reason=case.actual_output,
        )

    original = [
        CaseEvaluation(
            case=_case("prompt", "answer", "answer"),
            application_telemetry=ApplicationTelemetry(latency_ms=12),
            results=[
                _result("exact_match", EvaluationStatus.FAILED, 0),
                _result("answer_relevancy", EvaluationStatus.ERROR),
                _result("missing_metric", EvaluationStatus.ERROR),
            ],
        )
    ]

    updated = retry_errored_results(
        original,
        {"answer_relevancy": relevancy, "exact_match": evaluate_exact_match},
        max_workers=2,
        judge_metrics={"answer_relevancy"},
    )

    assert calls["count"] == 1
    assert original[0].results[1].status == EvaluationStatus.ERROR
    assert updated[0].results[0].status == EvaluationStatus.FAILED
    assert updated[0].results[0].score == 0
    assert updated[0].results[1].status == EvaluationStatus.PASSED
    assert updated[0].results[1].judge_telemetry is not None
    assert updated[0].results[2].status == EvaluationStatus.ERROR
    assert updated[0].application_telemetry is not None
    assert updated[0].application_telemetry.latency_ms == 12
    assert updated[0] is not original[0]
