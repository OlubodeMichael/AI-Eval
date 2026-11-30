from pathlib import Path

import pytest

from ai_eval.datasets.loader import (
    DatasetLoadError,
    load_dataset,
    parse_dataset,
)
from ai_eval.datasets.models import EvaluationCase
from ai_eval.runner.models import CaseEvaluation
from ai_eval.runner.preparation import prepare_evaluation_cases

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples" / "datasets"


def test_parse_json_dataset() -> None:
    """JSON text should be parsed from the filename extension."""

    content = """
    [
        {
            "input": "What is Python?",
            "actual_output": "A programming language."
        }
    ]
    """

    cases = parse_dataset(content, "dataset.json")

    assert len(cases) == 1
    assert isinstance(cases[0], EvaluationCase)


def test_parse_csv_dataset() -> None:
    """CSV text should be parsed from the filename extension."""

    content = (
        "input,actual_output\n"
        "What is Python?,A programming language.\n"
    )

    cases = parse_dataset(content, "dataset.csv")

    assert len(cases) == 1
    assert cases[0].actual_output == "A programming language."


def test_load_json_dataset() -> None:
    """A .json path should use the JSON loader."""

    cases = load_dataset(EXAMPLES_DIR / "sample.json")

    assert len(cases) == 2
    assert cases[0].input == "What is Python?"


def test_load_csv_dataset() -> None:
    """A .csv path should use the CSV loader."""

    cases = load_dataset(EXAMPLES_DIR / "sample.csv")

    assert len(cases) == 2
    assert cases[1].input == "What is FastAPI?"


def test_parse_uppercase_extension() -> None:
    """File extensions should match regardless of letter case."""

    content = """
    [
        {
            "input": "What is Python?",
            "actual_output": "A programming language."
        }
    ]
    """

    cases = parse_dataset(content, "DATASET.JSON")

    assert len(cases) == 1


def test_unsupported_dataset_format() -> None:
    """An unknown extension should be rejected before parsing."""

    with pytest.raises(DatasetLoadError):
        parse_dataset("hello", "notes.txt")


def test_load_unsupported_dataset_format(tmp_path: Path) -> None:
    """An unknown file type should be rejected before reading."""

    file_path = tmp_path / "notes.txt"
    file_path.write_text("hello", encoding="utf-8")

    with pytest.raises(DatasetLoadError):
        load_dataset(file_path)


def test_prepare_evaluation_cases() -> None:
    """Loaded cases should become records with no results yet."""

    cases = [
        EvaluationCase(
            input="What is Python?",
            actual_output="A programming language.",
        ),
        EvaluationCase(
            input="What is FastAPI?",
            actual_output="A Python web framework.",
        ),
    ]

    records = prepare_evaluation_cases(cases)

    assert len(records) == 2
    assert all(isinstance(record, CaseEvaluation) for record in records)
    assert records[0].case.input == "What is Python?"
    assert records[0].results == []
    assert records[1].results == []
