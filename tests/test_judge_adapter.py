import pytest

from ai_eval.benchmarking.judges import evaluate_with_judge
from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import EvaluationStatus


@pytest.fixture
def sample_case() -> EvaluationCase:
    """Return a case with enough evidence for a faithfulness check."""

    return EvaluationCase(
        input="Where is order #1042?",
        actual_output="Your order has shipped.",
        context=["Order #1042 shipped."],
    )


@pytest.mark.parametrize(
    "mode",
    ["llm", "hybrid", "system_one"],
)
def test_judge_modes(
    monkeypatch: pytest.MonkeyPatch,
    sample_case: EvaluationCase,
    mode: str,
) -> None:
    """Each mode should configure DeepEval without calling a real judge."""

    received_options: dict[str, object] = {}

    class FakeMetric:
        def __init__(self, **kwargs: object) -> None:
            received_options.update(kwargs)
            self.score = 0.9
            self.reason = "Mocked judgment."

        def measure(self, test_case: object) -> None:
            assert getattr(test_case, "input") == sample_case.input

    monkeypatch.setattr(
        "ai_eval.benchmarking.judges.FaithfulnessMetric",
        FakeMetric,
    )

    result = evaluate_with_judge(
        case=sample_case,
        metric_name="faithfulness",
        mode=mode,
    )

    assert received_options["eval_mode"] == mode
    assert received_options["threshold"] == 0.7
    assert received_options["include_reason"] is True
    assert received_options["async_mode"] is False
    if mode in ("llm", "hybrid"):
        assert received_options["model"].get_model_name() == "gpt-4.1"
    else:
        assert "model" not in received_options
    if mode in ("hybrid", "system_one"):
        assert received_options["system_one_model"] == "jev-latest"
    else:
        assert "system_one_model" not in received_options
    assert result.metric == f"faithfulness:{mode}"
    assert result.status == EvaluationStatus.PASSED
    assert result.score == 0.9
    assert result.reason == "Mocked judgment."


def test_failing_judgment(
    monkeypatch: pytest.MonkeyPatch,
    sample_case: EvaluationCase,
) -> None:
    """A score below the threshold should fail."""

    class FakeMetric:
        def __init__(self, **kwargs: object) -> None:
            self.score = 0.3
            self.reason = "The response adds unsupported information."

        def measure(self, test_case: object) -> None:
            return None

    monkeypatch.setattr(
        "ai_eval.benchmarking.judges.FaithfulnessMetric",
        FakeMetric,
    )

    result = evaluate_with_judge(
        case=sample_case,
        metric_name="faithfulness",
        mode="llm",
    )

    assert result.status == EvaluationStatus.FAILED
    assert result.score == 0.3
    assert result.metric == "faithfulness:llm"


def test_missing_evidence() -> None:
    """Faithfulness should skip when no evidence was supplied."""

    case = EvaluationCase(
        input="Where is order #1042?",
        actual_output="Your order has shipped.",
    )

    result = evaluate_with_judge(
        case=case,
        metric_name="faithfulness",
        mode="system_one",
    )

    assert result.status == EvaluationStatus.SKIPPED
    assert result.score is None
    assert result.metric == "faithfulness:system_one"
    assert result.reason == "No retrieval context was provided."


def test_judge_error(
    monkeypatch: pytest.MonkeyPatch,
    sample_case: EvaluationCase,
) -> None:
    """A judge exception should become an error without its raw message."""

    class FailingMetric:
        def __init__(self, **kwargs: object) -> None:
            return None

        def measure(self, test_case: object) -> None:
            raise RuntimeError("TYPESAFE_API_KEY=secret")

    monkeypatch.setattr(
        "ai_eval.benchmarking.judges.FaithfulnessMetric",
        FailingMetric,
    )

    result = evaluate_with_judge(
        case=sample_case,
        metric_name="faithfulness",
        mode="hybrid",
    )

    assert result.status == EvaluationStatus.ERROR
    assert result.score is None
    assert "secret" not in result.reason
    assert "RuntimeError" in result.reason


def test_invalid_threshold(
    monkeypatch: pytest.MonkeyPatch,
    sample_case: EvaluationCase,
) -> None:
    """An out-of-range threshold should fail before a judge is created."""

    class FakeMetric:
        def __init__(self, **kwargs: object) -> None:
            raise AssertionError("The judge should not be created.")

        def measure(self, test_case: object) -> None:
            return None

    monkeypatch.setattr(
        "ai_eval.benchmarking.judges.FaithfulnessMetric",
        FakeMetric,
    )

    result = evaluate_with_judge(
        case=sample_case,
        metric_name="faithfulness",
        mode="llm",
        threshold=1.5,
    )

    assert result.status == EvaluationStatus.ERROR
    assert result.score is None
    assert result.reason == "Threshold must be between 0 and 1."
