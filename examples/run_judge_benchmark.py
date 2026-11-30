import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from ai_eval.benchmarking.comparison import (
    find_disagreements,
    summarize_benchmark,
)
from ai_eval.benchmarking.loader import load_benchmark
from ai_eval.benchmarking.runner import run_benchmark

DATASET = (
    Path(__file__).resolve().parent
    / "datasets"
    / "faithfulness_benchmark.json"
)
MINIMUM_LIMIT = 1


def main() -> None:
    """Benchmark selected judges against the faithfulness reference set."""

    load_dotenv()
    args = _parse_args()
    examples = load_benchmark(DATASET)[: args.limit]
    modes = (
        ["llm", "hybrid", "system_one"]
        if args.mode == "all"
        else [args.mode]
    )
    predictions = run_benchmark(
        examples=examples,
        modes=modes,
    )

    print("\nJUDGE PREDICTIONS")
    for prediction in predictions:
        print(
            f"{prediction.case_id} | "
            f"{prediction.mode} | "
            f"Human: {prediction.human_label} | "
            f"Judge: {prediction.status.value} | "
            f"Score: {prediction.score} | "
            f"{prediction.latency_ms:.1f} ms"
        )
        print(f"  Reason: {prediction.reason}")

    print("\nBENCHMARK SUMMARY")
    print(json.dumps(summarize_benchmark(predictions), indent=2))

    print("\nDISAGREEMENTS")
    disagreements = find_disagreements(predictions)
    if not disagreements:
        print("None")
        return

    for item in disagreements:
        decisions = ", ".join(
            f"{mode}={status}"
            for mode, status in item.decisions
        )
        print(
            f"{item.case_id} | "
            f"Human: {item.human_label} | "
            f"{decisions}"
        )


def _parse_args() -> argparse.Namespace:
    """Read the judge mode and example limit from the command line."""

    parser = argparse.ArgumentParser(
        description="Benchmark AI judges against human labels.",
    )
    parser.add_argument(
        "--mode",
        choices=["llm", "hybrid", "system_one", "all"],
        default="llm",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
    )
    args = parser.parse_args()
    if args.limit < MINIMUM_LIMIT:
        parser.error("--limit must be at least 1.")
    return args


if __name__ == "__main__":
    main()
