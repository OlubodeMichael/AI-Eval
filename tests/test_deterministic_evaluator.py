from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.evaluators.models import EvaluationStatus


def test_exact_match_passed() -> None:
    """Identical output should pass with a perfect score."""

    case = EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
        expected_output="Python is a programming language.",
    )

    result = evaluate_exact_match(case)

    assert result.status == EvaluationStatus.PASSED
    assert result.score == 1.0
    assert result.threshold == 1.0


def test_exact_match_failed() -> None:
    """A different output should fail with a score of zero."""

    case = EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
        expected_output="Python is a database.",
    )

    result = evaluate_exact_match(case)

    assert result.status == EvaluationStatus.FAILED
    assert result.score == 0.0


def test_exact_match_skipped() -> None:
    """Missing reference text should skip the check instead of failing it."""

    case = EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
    )

    result = evaluate_exact_match(case)

    assert result.status == EvaluationStatus.SKIPPED
    assert result.score is None


def test_exact_match_case_sensitive() -> None:
    """Capitalization differences should fail an exact match."""

    case = EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
        expected_output="python is a programming language.",
    )

    result = evaluate_exact_match(case)

    assert result.status == EvaluationStatus.FAILED
    assert result.score == 0.0


def test_exact_match_different_punctuation() -> None:
    """Punctuation differences should fail an exact match."""

    case = EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
        expected_output="Python is a programming language",
    )

    result = evaluate_exact_match(case)

    assert result.status == EvaluationStatus.FAILED
    assert result.score == 0.0
