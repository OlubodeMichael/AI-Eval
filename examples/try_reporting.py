from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.reporting.export import (
    export_results_csv,
    export_summary_json,
)
from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.storage import (
    load_evaluation_run,
    save_evaluation_run,
)
from ai_eval.runner.engine import run_evaluations


def main() -> None:
    """Evaluate two cases and write a baseline, CSV, and summary."""

    cases = [
        EvaluationCase(
            input="What is Python?",
            actual_output="Python is a programming language.",
            expected_output="Python is a programming language.",
        ),
        EvaluationCase(
            input="What is FastAPI?",
            actual_output="FastAPI is a database.",
            expected_output="FastAPI is a Python web framework.",
        ),
    ]
    records = run_evaluations(
        cases,
        evaluators=[evaluate_exact_match],
    )
    run = EvaluationRun(
        app_version="v1.0.0",
        dataset_name="customer-support-tests",
        records=records,
    )

    baseline_path = save_evaluation_run(run, "reports/baseline.json")
    csv_path = export_results_csv(run, "reports/results.csv")
    summary_path = export_summary_json(run, "reports/summary.json")
    loaded = load_evaluation_run(baseline_path)

    print(f"Saved baseline: {baseline_path}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Reloaded run: {loaded.run_id}")
    print(summary_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
