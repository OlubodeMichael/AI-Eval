from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.regression.comparison import compare_runs
from ai_eval.runner.engine import run_evaluations

baseline_cases = [
    EvaluationCase(
        input="What is Python?",
        actual_output="Python is a programming language.",
        expected_output="Python is a programming language.",
    )
]

candidate_cases = [
    EvaluationCase(
        input="What is Python?",
        actual_output="Python is a type of database.",
        expected_output="Python is a programming language.",
    )
]

evaluators = [evaluate_exact_match]

baseline_results = run_evaluations(
    baseline_cases,
    evaluators,
)
candidate_results = run_evaluations(
    candidate_cases,
    evaluators,
)

changes = compare_runs(baseline_results, candidate_results)
for change in changes:
    print(change.model_dump_json(indent=2))
