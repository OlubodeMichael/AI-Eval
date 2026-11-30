import csv
import json
from io import StringIO

import pytest

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.reporting.downloads import (
    MAX_BASELINE_BYTES,
    BaselineUploadError,
    build_regression_download,
    build_run_downloads,
    compare_saved_baseline,
)
from ai_eval.reporting.models import EvaluationRun
from ai_eval.runner.engine import run_evaluations


def make_run(
    version: str,
    output: str,
    input_text: str = "What is Python?",
) -> EvaluationRun:
    """Create a small deterministic evaluation run."""

    cases = [
        EvaluationCase(
            input=input_text,
            actual_output=output,
            expected_output="A programming language.",
        )
    ]
    records = run_evaluations(cases, [evaluate_exact_match])
    return EvaluationRun(
        app_version=version,
        dataset_name="manual-entry",
        records=records,
    )


def test_evaluation_downloads() -> None:
    """Saved runs export JSON, CSV, and a summary from the same snapshot."""

    run = make_run("v1.0.0", "A programming language.")
    downloads = build_run_downloads(run)

    saved = EvaluationRun.model_validate_json(downloads["run.json"])
    assert saved.run_id == run.run_id
    assert saved.app_version == "v1.0.0"
    assert saved.records[0].results[0].status.value == "passed"

    rows = list(
        csv.DictReader(StringIO(downloads["results.csv"].decode()))
    )
    assert rows[0]["metric"] == "exact_match"
    assert rows[0]["status"] == "passed"
    assert rows[0]["score"] == "1.0"

    summary = json.loads(downloads["summary.json"])
    assert summary["app_version"] == "v1.0.0"
    assert summary["passed"] == 1
    assert summary["failed"] == 0
    assert summary["completed_pass_rate"] == 1.0


def test_baseline_comparison_and_export() -> None:
    """A passing baseline and a failing candidate produce a regression report."""

    baseline = make_run("v1.0.0", "A programming language.")
    candidate = make_run("v1.1.0", "A database.")
    content = build_run_downloads(baseline)["run.json"]

    changes = compare_saved_baseline(content, candidate)
    assert len(changes) == 1
    assert changes[0].metric == "exact_match"
    assert changes[0].classification == "regression"
    assert changes[0].baseline_score == 1.0
    assert changes[0].candidate_score == 0.0
    assert changes[0].reason == "A previously passing check now fails."

    report = json.loads(build_regression_download(content, candidate))
    assert report["baseline_app_version"] == "v1.0.0"
    assert report["candidate_app_version"] == "v1.1.0"
    assert report["summary"]["regressions"] == 1
    assert report["summary"]["improvements"] == 0
    assert report["summary"]["unchanged"] == 0
    assert report["summary"]["inconclusive"] == 0


def test_invalid_baseline_rejected() -> None:
    """Dataset JSON and oversized files are not saved evaluation runs."""

    candidate = make_run("v1.1.0", "A database.")
    dataset = b'[{"input": "What is Python?"}]'
    oversized = b"{" + (b" " * MAX_BASELINE_BYTES)

    with pytest.raises(BaselineUploadError, match="saved evaluation run"):
        compare_saved_baseline(dataset, candidate)
    with pytest.raises(BaselineUploadError, match="10 MB"):
        compare_saved_baseline(oversized, candidate)


def test_incompatible_dataset_rejected() -> None:
    """Comparison stops when the candidate case is not the baseline case."""

    baseline = make_run("v1.0.0", "A programming language.")
    candidate = make_run(
        "v1.1.0",
        "A programming language.",
        input_text="What is Java?",
    )
    content = build_run_downloads(baseline)["run.json"]

    with pytest.raises(ValueError, match="does not match"):
        compare_saved_baseline(content, candidate)
