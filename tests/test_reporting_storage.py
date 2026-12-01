import csv
import json
from pathlib import Path

import pytest

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.reporting.export import (
    export_results_csv,
    export_summary_json,
)
from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.storage import (
    ReportStorageError,
    load_evaluation_run,
    save_evaluation_run,
)
from ai_eval.runner.engine import run_evaluations


@pytest.fixture
def sample_run() -> EvaluationRun:
    """Return a run with one pass, one fail, and one skipped check."""

    cases = [
        EvaluationCase(
            input="What is Python?",
            actual_output="A programming language.",
            expected_output="A programming language.",
        ),
        EvaluationCase(
            input="What is FastAPI?",
            actual_output="A database.",
            expected_output="A Python web framework.",
        ),
        EvaluationCase(
            input="What is an LLM?",
            actual_output="A large language model.",
        ),
    ]
    records = run_evaluations(cases, [evaluate_exact_match])
    return EvaluationRun(
        app_version="v1.0.0",
        dataset_name="sample-tests",
        records=records,
    )


def test_save_and_load_run(
    tmp_path: Path,
    sample_run: EvaluationRun,
) -> None:
    """A saved run should reload as the same snapshot."""

    path = save_evaluation_run(sample_run, tmp_path / "runs" / "baseline.json")
    loaded = load_evaluation_run(path)

    assert loaded.run_id == sample_run.run_id
    assert loaded.app_version == "v1.0.0"
    assert loaded.dataset_name == "sample-tests"
    assert loaded.schema_version == 2
    assert len(loaded.records) == 3
    assert loaded.records[0].results[0].status.value == "passed"
    assert loaded.records[1].case.actual_output == "A database."


def test_invalid_json_is_rejected(tmp_path: Path) -> None:
    """Broken JSON should not be loaded as an evaluation run."""

    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ReportStorageError):
        load_evaluation_run(path)


def test_unsupported_schema_version(
    tmp_path: Path,
    sample_run: EvaluationRun,
) -> None:
    """A schema version newer than 2 should be rejected."""

    path = save_evaluation_run(sample_run, tmp_path / "baseline.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["schema_version"] = 3
    path.write_text(json.dumps(saved), encoding="utf-8")

    with pytest.raises(ReportStorageError):
        load_evaluation_run(path)


def test_export_csv(
    tmp_path: Path,
    sample_run: EvaluationRun,
) -> None:
    """CSV rows should keep a zero score distinct from a missing score."""

    path = export_results_csv(sample_run, tmp_path / "results.csv")

    with path.open(encoding="utf-8", newline="") as report_file:
        rows = list(csv.DictReader(report_file))

    assert [row["status"] for row in rows] == ["passed", "failed", "skipped"]
    assert rows[0]["score"] == "1.0"
    assert rows[1]["score"] == "0.0"
    assert rows[2]["score"] == ""
    assert rows[0]["case_index"] == "1"
    assert rows[2]["input"] == "What is an LLM?"
    assert json.loads(rows[0]["context"]) == []


def test_export_summary(
    tmp_path: Path,
    sample_run: EvaluationRun,
) -> None:
    """The summary should count completed checks separately from skipped ones."""

    path = export_summary_json(sample_run, tmp_path / "summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))

    assert summary["run_id"] == sample_run.run_id
    assert summary["app_version"] == "v1.0.0"
    assert summary["dataset_name"] == "sample-tests"
    assert summary["total_cases"] == 3
    assert summary["total_evaluations"] == 3
    assert summary["passed"] == 1
    assert summary["failed"] == 1
    assert summary["skipped"] == 1
    assert summary["errors"] == 0
    assert summary["completed_pass_rate"] == 0.5


def test_missing_run_file(tmp_path: Path) -> None:
    """A missing baseline file should raise a storage error."""

    with pytest.raises(ReportStorageError):
        load_evaluation_run(tmp_path / "missing.json")
