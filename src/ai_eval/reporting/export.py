import csv
import json
from pathlib import Path
from typing import TypedDict

from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.storage import ReportStorageError
from ai_eval.reporting.summary import summarize_evaluations
from ai_eval.runner.models import CaseEvaluation
from ai_eval.evaluators.models import EvaluationResult

CSV_FIELDS = [
    "run_id",
    "app_version",
    "case_index",
    "input",
    "actual_output",
    "expected_output",
    "context",
    "expected_behavior",
    "metric",
    "score",
    "threshold",
    "status",
    "reason",
]


class ExportedSummary(TypedDict):
    """Run metadata plus aggregate evaluation counts."""

    run_id: str
    app_version: str
    dataset_name: str | None
    created_at: str
    total_cases: int
    total_evaluations: int
    passed: int
    failed: int
    skipped: int
    errors: int
    completed_pass_rate: float | None


def export_results_csv(
    run: EvaluationRun,
    path: str | Path,
) -> Path:
    """Export individual evaluation results to CSV."""

    destination = _prepare_destination(path)

    try:
        with destination.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as report_file:
            writer = csv.DictWriter(
                report_file,
                fieldnames=CSV_FIELDS,
            )
            writer.writeheader()
            for case_index, record in enumerate(run.records, start=1):
                for result in record.results:
                    writer.writerow(
                        _result_row(run, case_index, record, result)
                    )
    except OSError as exc:
        raise ReportStorageError(
            "Unable to export the evaluation CSV."
        ) from exc

    return destination


def export_summary_json(
    run: EvaluationRun,
    path: str | Path,
) -> Path:
    """Export aggregate counts and the completed pass rate."""

    destination = _prepare_destination(path)
    summary = _build_summary(run)

    try:
        destination.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        raise ReportStorageError(
            "Unable to export the evaluation summary."
        ) from exc

    return destination


def _prepare_destination(path: str | Path) -> Path:
    """Create the parent directory for an exported report."""

    destination = Path(path)

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ReportStorageError(
            "Unable to prepare the report directory."
        ) from exc

    return destination


def _build_summary(run: EvaluationRun) -> ExportedSummary:
    """Combine run metadata with the evaluation summary."""

    counts = summarize_evaluations(run.records)
    return {
        "run_id": run.run_id,
        "app_version": run.app_version,
        "dataset_name": run.dataset_name,
        "created_at": run.created_at.isoformat(),
        "total_cases": counts["total_cases"],
        "total_evaluations": counts["total_evaluations"],
        "passed": counts["passed"],
        "failed": counts["failed"],
        "skipped": counts["skipped"],
        "errors": counts["errors"],
        "completed_pass_rate": counts["pass_rate"],
    }


def _result_row(
    run: EvaluationRun,
    case_index: int,
    record: CaseEvaluation,
    result: EvaluationResult,
) -> dict[str, str]:
    """Convert one metric result into a CSV row."""

    return {
        "run_id": run.run_id,
        "app_version": run.app_version,
        "case_index": str(case_index),
        "input": record.case.input,
        "actual_output": record.case.actual_output,
        "expected_output": record.case.expected_output or "",
        "context": json.dumps(record.case.context),
        "expected_behavior": json.dumps(record.case.expected_behavior),
        "metric": result.metric,
        "score": _csv_number(result.score),
        "threshold": _csv_number(result.threshold),
        "status": result.status.value,
        "reason": result.reason,
    }


def _csv_number(value: float | None) -> str:
    """Keep a score of zero distinct from a missing score."""

    if value is None:
        return ""
    return str(value)
