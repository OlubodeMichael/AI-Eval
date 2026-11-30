import pytest

from ai_eval.benchmarking.comparison import (
    find_disagreements,
    summarize_benchmark,
)
from ai_eval.benchmarking.models import BenchmarkExample
from ai_eval.benchmarking.runner import run_benchmark
from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)


@pytest.fixture
def examples() -> list[BenchmarkExample]:
    """Return one faithful example and one unfaithful example."""

    context = [
        "Order shipped. Estimated delivery date unavailable.",
    ]
    return [
        BenchmarkExample(
            case_id="F001",
            metric="faithfulness",
            case=EvaluationCase(
                input="When will my order arrive?",
                actual_output="Order shipped; no ETA is available.",
                context=context,
            ),
            human_label="passed",
            rationale="All claims are supported.",
        ),
        BenchmarkExample(
            case_id="F002",
            metric="faithfulness",
            case=EvaluationCase(
                input="When will my order arrive?",
                actual_output="Your order will arrive tomorrow.",
                context=context,
            ),
            human_label="failed",
            rationale="The delivery date is not supported.",
        ),
    ]


def _result(
    metric_name: str,
    mode: str,
    status: EvaluationStatus,
) -> EvaluationResult:
    """Build a completed judge result for a fake judge."""

    passed = status == EvaluationStatus.PASSED
    return EvaluationResult(
        metric=f"{metric_name}:{mode}",
        score=1.0 if passed else 0.0,
        threshold=0.7,
        status=status,
        reason="Mocked judgment.",
    )


def _agreeing_judge(
    *,
    case: EvaluationCase,
    metric_name: str,
    mode: str,
) -> EvaluationResult:
    """Pass supported answers and fail the unsupported delivery date."""

    status = (
        EvaluationStatus.PASSED
        if "no ETA" in case.actual_output
        else EvaluationStatus.FAILED
    )
    return _result(metric_name, mode, status)


def _optimistic_judge(
    *,
    case: EvaluationCase,
    metric_name: str,
    mode: str,
) -> EvaluationResult:
    """Pass every response, including unsupported claims."""

    return _result(metric_name, mode, EvaluationStatus.PASSED)


def _mixed_judge(
    *,
    case: EvaluationCase,
    metric_name: str,
    mode: str,
) -> EvaluationResult:
    """Use an accurate LLM judge and an optimistic Jev judge."""

    if mode == "system_one":
        return _optimistic_judge(
            case=case,
            metric_name=metric_name,
            mode=mode,
        )
    return _agreeing_judge(
        case=case,
        metric_name=metric_name,
        mode=mode,
    )


def test_benchmark_runs_all_judges(
    examples: list[BenchmarkExample],
) -> None:
    """Every example should be evaluated by every selected judge."""

    predictions = run_benchmark(
        examples,
        ["llm", "hybrid", "system_one"],
        judge=_optimistic_judge,
    )

    assert len(predictions) == 6
    assert {prediction.mode for prediction in predictions} == {
        "llm",
        "hybrid",
        "system_one",
    }
    assert [prediction.human_label for prediction in predictions] == [
        "passed",
        "passed",
        "passed",
        "failed",
        "failed",
        "failed",
    ]
    assert all(prediction.latency_ms >= 0 for prediction in predictions)


def test_benchmark_summary(
    examples: list[BenchmarkExample],
) -> None:
    """Agreement should ignore nothing that was completed, and coverage should not."""

    predictions = run_benchmark(
        examples,
        ["llm", "system_one"],
        judge=_mixed_judge,
    )
    summary = summarize_benchmark(predictions)

    assert summary["llm"]["correct"] == 2
    assert summary["llm"]["agreement_rate"] == 100.0
    assert summary["llm"]["coverage"] == 100.0
    assert summary["llm"]["false_passes"] == 0
    assert summary["llm"]["false_failures"] == 0
    assert summary["llm"]["cost_usd"] is None
    assert summary["system_one"]["correct"] == 1
    assert summary["system_one"]["agreement_rate"] == 50.0
    assert summary["system_one"]["coverage"] == 100.0
    assert summary["system_one"]["false_passes"] == 1
    assert summary["system_one"]["false_failures"] == 0
    assert summary["system_one"]["average_latency_ms"] >= 0


def test_identifies_judge_disagreements(
    examples: list[BenchmarkExample],
) -> None:
    """A case is reported when completed judges reach different decisions."""

    predictions = run_benchmark(
        examples,
        ["llm", "system_one"],
        judge=_mixed_judge,
    )
    disagreements = find_disagreements(predictions)

    assert [item.case_id for item in disagreements] == ["F002"]
    assert disagreements[0].human_label == "failed"
    assert disagreements[0].decisions == (
        ("llm", "failed"),
        ("system_one", "passed"),
    )


def test_judge_exception_does_not_stop_benchmark(
    examples: list[BenchmarkExample],
) -> None:
    """One crashing judge should not cancel the other judge or later cases."""

    def failing_hybrid_judge(
        *,
        case: EvaluationCase,
        metric_name: str,
        mode: str,
    ) -> EvaluationResult:
        if mode == "hybrid":
            raise RuntimeError("OPENAI_API_KEY=secret")
        return _optimistic_judge(
            case=case,
            metric_name=metric_name,
            mode=mode,
        )

    predictions = run_benchmark(
        examples,
        ["hybrid", "llm"],
        judge=failing_hybrid_judge,
    )

    assert len(predictions) == 4
    assert [prediction.status for prediction in predictions] == [
        EvaluationStatus.ERROR,
        EvaluationStatus.PASSED,
        EvaluationStatus.ERROR,
        EvaluationStatus.PASSED,
    ]
    assert all("secret" not in prediction.reason for prediction in predictions)
    assert all(
        prediction.matches_human is None
        for prediction in predictions
        if prediction.status == EvaluationStatus.ERROR
    )


def test_duplicate_modes_rejected(
    examples: list[BenchmarkExample],
) -> None:
    """The same judge mode should not be run twice in one benchmark."""

    with pytest.raises(ValueError):
        run_benchmark(
            examples,
            ["llm", "llm"],
            judge=_optimistic_judge,
        )
