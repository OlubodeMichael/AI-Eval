import json
from pathlib import Path

import pytest

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.evaluators.models import EvaluationResult
from ai_eval.regression.workflow import run_regression_workflow
from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.storage import (
    ReportStorageError,
    load_evaluation_run,
    save_evaluation_run,
)
from ai_eval.runner.engine import run_evaluations


def _write_dataset(path: Path, cases: list[EvaluationCase]) -> Path:
    """Save evaluation cases as a JSON dataset."""

    path.write_text(
        json.dumps(
            [case.model_dump(mode="json") for case in cases],
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def _baseline_cases() -> list[EvaluationCase]:
    """Return the version 1.0 responses used as the saved baseline."""

    return [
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
            input="What is JSON?",
            actual_output="A data format.",
            expected_output="A data format.",
        ),
    ]


def _candidate_cases() -> list[EvaluationCase]:
    """Return updated responses with one regression and one improvement."""

    return [
        EvaluationCase(
            input="What is Python?",
            actual_output="A snake.",
            expected_output="A programming language.",
        ),
        EvaluationCase(
            input="What is FastAPI?",
            actual_output="A Python web framework.",
            expected_output="A Python web framework.",
        ),
        EvaluationCase(
            input="What is JSON?",
            actual_output="A data format.",
            expected_output="A data format.",
        ),
    ]


@pytest.fixture
def sample_files(tmp_path: Path) -> dict[str, Path]:
    """Save a baseline run and a compatible candidate dataset."""

    records = run_evaluations(_baseline_cases(), [evaluate_exact_match])
    baseline = EvaluationRun(
        app_version="v1.0.0",
        dataset_name="demo-tests",
        records=records,
    )
    baseline_path = save_evaluation_run(
        baseline,
        tmp_path / "baseline.json",
    )
    candidate_path = _write_dataset(
        tmp_path / "candidate_cases.json",
        _candidate_cases(),
    )
    return {
        "baseline": baseline_path,
        "candidate": candidate_path,
        "output": tmp_path / "output",
    }


def test_complete_regression_workflow(
    sample_files: dict[str, Path],
) -> None:
    """A saved baseline and new responses should produce a regression report."""

    result = run_regression_workflow(
        baseline_path=sample_files["baseline"],
        candidate_dataset_path=sample_files["candidate"],
        candidate_version="v1.1.0",
        evaluators=[evaluate_exact_match],
        output_dir=sample_files["output"],
    )

    assert result.summary == {
        "total_comparisons": 3,
        "regressions": 1,
        "improvements": 1,
        "unchanged": 1,
        "inconclusive": 0,
    }
    assert [change.classification for change in result.changes] == [
        "regression",
        "improvement",
        "unchanged",
    ]
    loaded = load_evaluation_run(sample_files["output"] / "candidate.json")
    assert loaded.app_version == "v1.1.0"
    assert (sample_files["output"] / "candidate_results.csv").exists()
    assert (sample_files["output"] / "candidate_summary.json").exists()
    report = json.loads(
        (sample_files["output"] / "regression_report.json").read_text(
            encoding="utf-8",
        )
    )
    assert report["baseline_app_version"] == "v1.0.0"
    assert report["candidate_app_version"] == "v1.1.0"
    assert report["summary"] == result.summary


def test_incompatible_cases_rejected_before_evaluation(
    sample_files: dict[str, Path],
    tmp_path: Path,
) -> None:
    """A different question should stop the workflow before any metric runs."""

    def fail_if_called(case: EvaluationCase) -> EvaluationResult:
        raise AssertionError("Evaluator should not run.")

    incompatible = [
        EvaluationCase(
            input="What is Rust?",
            actual_output="A programming language.",
            expected_output="A programming language.",
        ),
        *_candidate_cases()[1:],
    ]
    candidate_path = _write_dataset(
        tmp_path / "incompatible.json",
        incompatible,
    )

    with pytest.raises(ValueError, match="does not match"):
        run_regression_workflow(
            baseline_path=sample_files["baseline"],
            candidate_dataset_path=candidate_path,
            candidate_version="v1.1.0",
            evaluators=[fail_if_called],
            output_dir=sample_files["output"],
        )


def test_missing_baseline(
    sample_files: dict[str, Path],
    tmp_path: Path,
) -> None:
    """A missing baseline file should be reported as a storage error."""

    with pytest.raises(ReportStorageError):
        run_regression_workflow(
            baseline_path=tmp_path / "missing.json",
            candidate_dataset_path=sample_files["candidate"],
            candidate_version="v1.1.0",
            evaluators=[evaluate_exact_match],
            output_dir=sample_files["output"],
        )


def test_requires_evaluators(sample_files: dict[str, Path]) -> None:
    """The workflow should refuse to run when no metrics are selected."""

    with pytest.raises(ValueError, match="At least one evaluator"):
        run_regression_workflow(
            baseline_path=sample_files["baseline"],
            candidate_dataset_path=sample_files["candidate"],
            candidate_version="v1.1.0",
            evaluators=[],
            output_dir=sample_files["output"],
        )
