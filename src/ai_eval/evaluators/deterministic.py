from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)


def evaluate_exact_match(
    case: EvaluationCase,
) -> EvaluationResult:
    """Check whether actual_output exactly matches expected_output.

    Returns an EvaluationResult with the score, status, threshold,
    and explanation.
    """

    if not case.expected_output:
        return EvaluationResult(
            metric="exact_match",
            score=None,
            threshold=None,
            status=EvaluationStatus.SKIPPED,
            reason="Expected output was not provided.",
        )

    is_match = case.actual_output == case.expected_output
    score = 1.0 if is_match else 0.0
    status = (
        EvaluationStatus.PASSED
        if is_match
        else EvaluationStatus.FAILED
    )
    reason = (
        "Actual output matches expected output."
        if is_match
        else "Actual output does not match expected output."
    )

    return EvaluationResult(
        metric="exact_match",
        score=score,
        threshold=1.0,
        status=status,
        reason=reason,
    )
