"""In-memory report downloads for the local evaluation workspace."""

from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from ai_eval.datasets.models import EvaluationCase
from ai_eval.regression.comparison import compare_runs
from ai_eval.regression.models import RegressionChange
from ai_eval.regression.reporting import export_regression_report
from ai_eval.reporting.export import (
    export_results_csv,
    export_summary_json,
)
from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.storage import save_evaluation_run

MAX_BASELINE_BYTES = 10_000_000


class BaselineUploadError(ValueError):
    """Raised when an uploaded baseline is invalid."""


def build_run_downloads(run: EvaluationRun) -> dict[str, bytes]:
    """Prepare downloadable files from an evaluation run."""

    with TemporaryDirectory() as directory:
        root = Path(directory)
        run_path = root / "run.json"
        csv_path = root / "results.csv"
        summary_path = root / "summary.json"
        save_evaluation_run(run, run_path)
        export_results_csv(run, csv_path)
        export_summary_json(run, summary_path)
        return {
            "run.json": run_path.read_bytes(),
            "results.csv": csv_path.read_bytes(),
            "summary.json": summary_path.read_bytes(),
        }


def load_uploaded_baseline(content: bytes) -> EvaluationRun:
    """Validate an uploaded baseline snapshot."""

    if len(content) > MAX_BASELINE_BYTES:
        raise BaselineUploadError(
            "The baseline file must be 10 MB or smaller."
        )
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BaselineUploadError(
            "The baseline file must be UTF-8 text."
        ) from exc
    try:
        return EvaluationRun.model_validate_json(text)
    except ValidationError as exc:
        raise BaselineUploadError(
            "The uploaded file is not a saved evaluation run."
        ) from exc


def compare_saved_baseline(
    baseline_content: bytes,
    candidate: EvaluationRun,
) -> list[RegressionChange]:
    """Compare a candidate run with an uploaded baseline snapshot."""

    baseline = load_uploaded_baseline(baseline_content)
    return _compare_loaded_baseline(baseline, candidate)


def build_regression_download(
    baseline_content: bytes,
    candidate: EvaluationRun,
) -> bytes:
    """Prepare a downloadable regression report."""

    baseline = load_uploaded_baseline(baseline_content)
    changes = _compare_loaded_baseline(baseline, candidate)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "regression_report.json"
        export_regression_report(
            baseline,
            candidate,
            changes,
            path,
        )
        return path.read_bytes()


def _compare_loaded_baseline(
    baseline: EvaluationRun,
    candidate: EvaluationRun,
) -> list[RegressionChange]:
    """Reject mismatched cases, then compare the saved results."""

    _require_compatible_cases(baseline, candidate)
    return compare_runs(baseline.records, candidate.records)


def _require_compatible_cases(
    baseline: EvaluationRun,
    candidate: EvaluationRun,
) -> None:
    """Reject a candidate run that does not use the baseline cases."""

    records = baseline.records
    if len(records) != len(candidate.records):
        raise ValueError(
            "Baseline and candidate runs must contain "
            "the same number of cases."
        )
    for index, (old_record, new_record) in enumerate(
        zip(records, candidate.records, strict=True),
        start=1,
    ):
        if _cases_match(old_record.case, new_record.case):
            continue
        raise ValueError(
            f"Candidate case {index} does not match the baseline case."
        )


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
