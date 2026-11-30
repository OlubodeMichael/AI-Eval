import json
from pathlib import Path

import pytest

from ai_eval.datasets.loader import (
    DatasetLoadError,
    load_json_dataset,
    parse_json_dataset,
)
from ai_eval.datasets.models import EvaluationCase


def test_valid_json_dataset() -> None:
    """A JSON array of complete cases should become EvaluationCase objects."""

    content = json.dumps([
        {
            "input": "What is Python?",
            "actual_output": "A programming language.",
        },
        {
            "input": "What is FastAPI?",
            "actual_output": "A Python API framework.",
        },
    ])

    cases = parse_json_dataset(content)

    assert len(cases) == 2
    assert all(isinstance(case, EvaluationCase) for case in cases)


def test_load_json_file(tmp_path: Path) -> None:
    """Loading a JSON file should return the cases inside it."""

    dataset_file = tmp_path / "sample.json"
    dataset_file.write_text(
        json.dumps([
            {
                "input": "What is AI?",
                "actual_output": "Artificial intelligence.",
            }
        ]),
        encoding="utf-8",
    )

    cases = load_json_dataset(dataset_file)

    assert len(cases) == 1
    assert cases[0].input == "What is AI?"


def test_invalid_json_format() -> None:
    """Malformed JSON should raise a dataset load error."""

    with pytest.raises(DatasetLoadError):
        parse_json_dataset("{invalid json}")


def test_missing_required_field() -> None:
    """A case without actual_output should fail validation."""

    content = json.dumps([
        {
            "input": "What is Python?",
        }
    ])

    with pytest.raises(DatasetLoadError):
        parse_json_dataset(content)


def test_dataset_must_be_an_array() -> None:
    """A JSON object is not a dataset."""

    content = json.dumps({
        "input": "What is Python?",
        "actual_output": "A programming language.",
    })

    with pytest.raises(DatasetLoadError):
        parse_json_dataset(content)


def test_empty_dataset() -> None:
    """An empty array should be rejected."""

    with pytest.raises(DatasetLoadError):
        parse_json_dataset("[]")
