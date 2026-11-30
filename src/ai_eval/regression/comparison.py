from ai_eval.evaluators.models import (
    EvaluationResult,
    EvaluationStatus,
)
from ai_eval.regression.models import (
    Classification,
    RegressionChange,
)
from ai_eval.runner.models import CaseEvaluation

COMPLETED = {
    EvaluationStatus.PASSED,
    EvaluationStatus.FAILED,
}
SIGNIFICANT_SCORE_CHANGE = 0.10
SCORE_DELTA_DIGITS = 4


def compare_runs(
    baseline: list[CaseEvaluation],
    candidate: list[CaseEvaluation],
    *,
    score_tolerance: float = SIGNIFICANT_SCORE_CHANGE,
) -> list[RegressionChange]:
    """Compare two evaluation runs that use the same cases in the same order."""

    if len(baseline) != len(candidate):
        raise ValueError(
            "Baseline and candidate runs must contain the same number of cases."
        )

    changes: list[RegressionChange] = []
    paired_cases = zip(baseline, candidate, strict=True)
    for case_index, (old_record, new_record) in enumerate(
        paired_cases,
        start=1,
    ):
        changes.extend(
            _compare_case(
                case_index,
                old_record,
                new_record,
                score_tolerance,
            )
        )
    return changes


def _by_metric(
    record: CaseEvaluation,
) -> dict[str, EvaluationResult]:
    """Index a case's results by metric name."""

    results = {
        result.metric: result
        for result in record.results
    }
    if len(results) != len(record.results):
        raise ValueError(
            "Duplicate metric names within an evaluation case."
        )
    return results


def _compare_case(
    case_index: int,
    old_record: CaseEvaluation,
    new_record: CaseEvaluation,
    score_tolerance: float,
) -> list[RegressionChange]:
    """Compare every metric shared by one pair of cases."""

    old_results = _by_metric(old_record)
    new_results = _by_metric(new_record)
    cases_match = _cases_match(old_record, new_record)
    metrics = sorted(set(old_results) | set(new_results))
    return [
        _compare_metric(
            case_index,
            old_record.case.input,
            metric,
            old_results.get(metric),
            new_results.get(metric),
            cases_match,
            score_tolerance,
        )
        for metric in metrics
    ]


def _cases_match(
    old_record: CaseEvaluation,
    new_record: CaseEvaluation,
) -> bool:
    """Return whether two cases match apart from the generated response."""

    return old_record.case.model_dump(
        exclude={"actual_output"},
    ) == new_record.case.model_dump(
        exclude={"actual_output"},
    )


def _compare_metric(
    case_index: int,
    case_input: str,
    metric: str,
    baseline: EvaluationResult | None,
    candidate: EvaluationResult | None,
    cases_match: bool,
    score_tolerance: float,
) -> RegressionChange:
    """Classify one metric, or mark the comparison inconclusive."""

    if not cases_match:
        return _change(
            case_index,
            case_input,
            metric,
            baseline,
            candidate,
            "inconclusive",
            None,
            "The evaluation cases do not match.",
        )

    blocker = _comparison_blocker(baseline, candidate)
    if blocker is not None:
        return _change(
            case_index,
            case_input,
            metric,
            baseline,
            candidate,
            "inconclusive",
            None,
            blocker,
        )

    assert baseline is not None and candidate is not None
    assert baseline.score is not None and candidate.score is not None
    delta = round(candidate.score - baseline.score, SCORE_DELTA_DIGITS)
    classification, reason = _classify(
        baseline.status,
        candidate.status,
        delta,
        score_tolerance,
    )
    return _change(
        case_index,
        case_input,
        metric,
        baseline,
        candidate,
        classification,
        delta,
        reason,
    )


def _comparison_blocker(
    baseline: EvaluationResult | None,
    candidate: EvaluationResult | None,
) -> str | None:
    """Return why two results cannot be compared, if they cannot."""

    if baseline is None:
        return "The metric is missing from the baseline run."
    if candidate is None:
        return "The metric is missing from the candidate run."
    if baseline.threshold != candidate.threshold:
        return "The evaluation thresholds do not match."
    return _incomplete_reason(baseline.status, candidate.status)


def _incomplete_reason(
    baseline_status: EvaluationStatus,
    candidate_status: EvaluationStatus,
) -> str | None:
    """Explain a skipped or errored result that blocks comparison."""

    statuses = {baseline_status, candidate_status}
    if statuses <= COMPLETED:
        return None
    if EvaluationStatus.SKIPPED in statuses and EvaluationStatus.ERROR in statuses:
        return "A skipped or errored check cannot be compared."
    if EvaluationStatus.ERROR in statuses:
        return "An errored check cannot be compared."
    return "A skipped check cannot be compared."


def _classify(
    baseline_status: EvaluationStatus,
    candidate_status: EvaluationStatus,
    delta: float,
    score_tolerance: float,
) -> tuple[Classification, str]:
    """Classify a completed comparison from status changes and score movement."""

    if (
        baseline_status == EvaluationStatus.PASSED
        and candidate_status == EvaluationStatus.FAILED
    ):
        return "regression", "A previously passing check now fails."

    if (
        baseline_status == EvaluationStatus.FAILED
        and candidate_status == EvaluationStatus.PASSED
    ):
        return "improvement", "A previously failing check now passes."

    if delta <= -score_tolerance:
        return "regression", f"The score declined by {abs(delta):.2f}."

    if delta >= score_tolerance:
        return "improvement", f"The score improved by {delta:.2f}."

    return "unchanged", "No meaningful change was detected."


def _change(
    case_index: int,
    case_input: str,
    metric: str,
    baseline: EvaluationResult | None,
    candidate: EvaluationResult | None,
    classification: Classification,
    score_delta: float | None,
    reason: str,
) -> RegressionChange:
    """Build one regression change from the two sides of a comparison."""

    return RegressionChange(
        case_index=case_index,
        input=case_input,
        metric=metric,
        classification=classification,
        baseline_status=None if baseline is None else baseline.status,
        candidate_status=None if candidate is None else candidate.status,
        baseline_score=None if baseline is None else baseline.score,
        candidate_score=None if candidate is None else candidate.score,
        score_delta=score_delta,
        reason=reason,
    )
