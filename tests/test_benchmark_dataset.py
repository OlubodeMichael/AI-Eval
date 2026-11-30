import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_eval.benchmarking.loader import (
    BenchmarkLoadError,
    load_benchmark,
)
from ai_eval.benchmarking.models import BenchmarkExample
from ai_eval.datasets.models import EvaluationCase

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "datasets"
    / "faithfulness_benchmark.json"
)


def test_load_reference_benchmark() -> None:
    """The reference file should contain six passes and six failures."""

    examples = load_benchmark(DATASET_PATH)

    assert len(examples) == 12
    labels = [example.human_label for example in examples]
    assert labels.count("passed") == 6
    assert labels.count("failed") == 6
    assert all(
        example.metric == "faithfulness"
        for example in examples
    )


def test_benchmark_requires_context() -> None:
    """A faithfulness label without evidence should be rejected."""

    with pytest.raises(ValidationError):
        BenchmarkExample(
            case_id="F099",
            metric="faithfulness",
            case=EvaluationCase(
                input="When will order #1042 arrive?",
                actual_output="Your order has shipped.",
            ),
            human_label="passed",
            rationale="No evidence was supplied.",
        )


def test_reject_invalid_human_label() -> None:
    """Reference labels are only passed or failed."""

    with pytest.raises(ValidationError):
        BenchmarkExample.model_validate({
            "case_id": "F099",
            "metric": "faithfulness",
            "case": {
                "input": "When will order #1042 arrive?",
                "actual_output": "Your order has shipped.",
                "context": ["Order #1042 has shipped."],
            },
            "human_label": "skipped",
            "rationale": "Skipped is not a reference judgment.",
        })


def test_reject_duplicate_ids(tmp_path: Path) -> None:
    """Two examples cannot share a case ID."""

    example = {
        "case_id": "F001",
        "metric": "faithfulness",
        "case": {
            "input": "When will order #1042 arrive?",
            "actual_output": "Your order has shipped.",
            "context": ["Order #1042 has shipped."],
        },
        "human_label": "passed",
        "rationale": "The shipment claim is supported.",
    }
    dataset_file = tmp_path / "benchmark.json"
    dataset_file.write_text(
        json.dumps([example, example]),
        encoding="utf-8",
    )

    with pytest.raises(BenchmarkLoadError):
        load_benchmark(dataset_file)


def test_missing_benchmark_file(tmp_path: Path) -> None:
    """A missing benchmark file should raise a benchmark load error."""

    with pytest.raises(BenchmarkLoadError):
        load_benchmark(tmp_path / "missing.json")
