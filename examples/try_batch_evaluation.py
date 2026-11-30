import json

from ai_eval.evaluators.deepeval_adapter import (
    evaluate_answer_relevancy,
    evaluate_faithfulness,
)
from ai_eval.evaluators.deterministic import (
    evaluate_exact_match,
)
from ai_eval.reporting.summary import summarize_evaluations
from ai_eval.runner.engine import run_dataset


def main() -> None:
    """Load the Day 4 sample and print every result plus a summary."""

    records = run_dataset(
        "examples/datasets/day4_sample.json",
        evaluators=[
            evaluate_exact_match,
            evaluate_answer_relevancy,
            evaluate_faithfulness,
        ],
    )

    for index, record in enumerate(records, start=1):
        print(f"\nEvaluation Case #{index}")
        print(f"Input: {record.case.input}")

        for result in record.results:
            print(
                f"  {result.metric}: "
                f"{result.status.value} "
                f"(score={result.score})"
            )
            print(f"  Reason: {result.reason}")

    summary = summarize_evaluations(records)
    print("\nEvaluation Summary")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
