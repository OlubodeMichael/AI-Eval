from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ai_eval.datasets.loader import load_dataset
from ai_eval.datasets.models import EvaluationCase
from ai_eval.regression.comparison import compare_runs
from ai_eval.regression.models import RegressionChange
from ai_eval.regression.reporting import (
    export_regression_report,
    summarize_regressions,
)
from ai_eval.reporting.export import (
    export_results_csv,
    export_summary_json,
)
from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.storage import (
    load_evaluation_run,
    save_evaluation_run,
)
from ai_eval.runner.engine import Evaluator, run_evaluations


@dataclass(frozen=True)
class RegressionWorkflowResult:
    """Outputs from a completed regression workflow."""

    candidate_run: EvaluationRun
    changes: list[RegressionChange]
    summary: dict[str, int]
    output_dir: Path


def validate_comparable_cases(
    baseline: EvaluationRun,
    candidate_cases: Sequence[EvaluationCase],
) -> None:
    """Reject a candidate dataset that does not match the baseline cases."""

    records = baseline.records
    if len(records) != len(candidate_cases):
        raise ValueError(
            "Baseline and candidate datasets must contain "
            "the same number of cases."
        )

    for index, (record, candidate_case) in enumerate(
        zip(records, candidate_cases, strict=True),
        start=1,
    ):
        if _cases_match(record.case, candidate_case):
            continue
        raise ValueError(
            f"Candidate case {index} does not match the baseline case."
        )


def run_regression_workflow(
    baseline_path: str | Path,
    candidate_dataset_path: str | Path,
    candidate_version: str,
    evaluators: Sequence[Evaluator],
    output_dir: str | Path,
) -> RegressionWorkflowResult:
    """Evaluate a new version and compare it with a saved baseline."""

    _require_evaluators(evaluators)
    baseline = load_evaluation_run(baseline_path)
    candidate_cases = load_dataset(candidate_dataset_path)
    validate_comparable_cases(baseline, candidate_cases)
    candidate_run = _evaluate_candidate(
        candidate_cases,
        candidate_version,
        baseline.dataset_name,
        evaluators,
    )
    changes = compare_runs(baseline.records, candidate_run.records)
    summary = summarize_regressions(changes)
    destination = _write_reports(
        baseline,
        candidate_run,
        changes,
        output_dir,
    )
    return RegressionWorkflowResult(
        candidate_run=candidate_run,
        changes=changes,
        summary=summary,
        output_dir=destination,
    )


def _require_evaluators(evaluators: Sequence[Evaluator]) -> None:
    """Stop before evaluation when no metrics were selected."""

    if evaluators:
        return
    raise ValueError("At least one evaluator is required.")


def _cases_match(
    baseline_case: EvaluationCase,
    candidate_case: EvaluationCase,
) -> bool:
    """Return whether two cases match apart from the generated response."""

    return baseline_case.model_dump(
        exclude={"actual_output"},
    ) == candidate_case.model_dump(
        exclude={"actual_output"},
    )


def _evaluate_candidate(
    candidate_cases: Sequence[EvaluationCase],
    candidate_version: str,
    dataset_name: str | None,
    evaluators: Sequence[Evaluator],
) -> EvaluationRun:
    """Run the selected metrics and store them as a candidate snapshot."""

    records = run_evaluations(list(candidate_cases), evaluators)
    return EvaluationRun(
        app_version=candidate_version,
        dataset_name=dataset_name,
        records=records,
    )


def _write_reports(
    baseline: EvaluationRun,
    candidate_run: EvaluationRun,
    changes: list[RegressionChange],
    output_dir: str | Path,
) -> Path:
    """Save the candidate run, its exports, and the regression report."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    save_evaluation_run(candidate_run, destination / "candidate.json")
    export_results_csv(candidate_run, destination / "candidate_results.csv")
    export_summary_json(candidate_run, destination / "candidate_summary.json")
    export_regression_report(
        baseline,
        candidate_run,
        changes,
        destination / "regression_report.json",
    )
    return destination
