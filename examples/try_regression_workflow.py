import json
from pathlib import Path

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.regression.workflow import run_regression_workflow
from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.storage import save_evaluation_run
from ai_eval.runner.engine import run_evaluations


def main() -> None:
    """Compare a saved baseline with updated responses."""

    directory = Path("reports/day6_demo")
    directory.mkdir(parents=True, exist_ok=True)
    evaluators = [evaluate_exact_match]
    baseline_cases = [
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
    candidate_cases = [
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
    baseline_records = run_evaluations(
        baseline_cases,
        evaluators,
    )
    baseline = EvaluationRun(
        app_version="v1.0.0",
        dataset_name="demo-tests",
        records=baseline_records,
    )
    baseline_path = directory / "baseline.json"
    save_evaluation_run(
        baseline,
        baseline_path,
    )
    candidate_path = directory / "candidate_cases.json"
    candidate_path.write_text(
        json.dumps(
            [
                case.model_dump(mode="json")
                for case in candidate_cases
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    result = run_regression_workflow(
        baseline_path=baseline_path,
        candidate_dataset_path=candidate_path,
        candidate_version="v1.1.0",
        evaluators=evaluators,
        output_dir=directory / "output",
    )
    print("\nREGRESSION SUMMARY")
    print(json.dumps(result.summary, indent=2))
    print("\nINDIVIDUAL CHANGES")
    for change in result.changes:
        print(
            f"{change.input}: "
            f"{change.classification} "
            f"(delta={change.score_delta})"
        )
    print(f"\nReports saved to: {result.output_dir}")


if __name__ == "__main__":
    main()
