from pathlib import Path

import pytest

from ai_eval.datasets.loader import (
    DatasetLoadError,
    load_csv_dataset,
    parse_csv_dataset,
)
from ai_eval.datasets.models import EvaluationCase


def test_valid_csv_dataset() -> None:
    """A CSV with complete rows should become EvaluationCase objects."""

    content = (
        "input,actual_output,expected_output\n"
        "What is Python?,Python is a programming language.,"
        "Python is a high-level programming language.\n"
        "What is FastAPI?,FastAPI is a Python web framework.,"
        "FastAPI is a framework for building APIs.\n"
    )

    cases = parse_csv_dataset(content)

    assert len(cases) == 2
    assert all(isinstance(case, EvaluationCase) for case in cases)


def test_csv_file_loading(tmp_path: Path) -> None:
    """Loading a CSV file should return the cases inside it."""

    file_path = tmp_path / "test.csv"
    file_path.write_text(
        "input,actual_output\n"
        "What is AI?,Artificial intelligence.\n",
        encoding="utf-8",
    )

    cases = load_csv_dataset(file_path)

    assert len(cases) == 1
    assert cases[0].input == "What is AI?"


def test_missing_required_column() -> None:
    """A row without actual_output should fail validation."""

    content = (
        "input\n"
        "What is Python?\n"
    )

    with pytest.raises(DatasetLoadError):
        parse_csv_dataset(content)


def test_empty_csv_dataset() -> None:
    """A header with no rows should be rejected."""

    content = "input,actual_output\n"

    with pytest.raises(DatasetLoadError):
        parse_csv_dataset(content)


def test_invalid_csv_row() -> None:
    """An empty input should fail validation."""

    content = (
        "input,actual_output\n"
        ",A programming language.\n"
    )

    with pytest.raises(DatasetLoadError):
        parse_csv_dataset(content)


def test_csv_with_context() -> None:
    """A JSON array stored in a cell should become a context list."""

    content = (
        "input,actual_output,context\n"
        'Where is order 1042?,It shipped.,"[""Order shipped.""]"\n'
    )

    cases = parse_csv_dataset(content)

    assert cases[0].context == ["Order shipped."]


def test_invalid_context_json() -> None:
    """A list cell that is not JSON should fail before validation."""

    content = (
        "input,actual_output,context\n"
        "What is Python?,A language.,not-json\n"
    )

    with pytest.raises(DatasetLoadError):
        parse_csv_dataset(content)


def test_nonexistent_csv_file(tmp_path: Path) -> None:
    """A missing CSV file should raise a dataset load error."""

    file_path = tmp_path / "missing.csv"

    with pytest.raises(DatasetLoadError):
        load_csv_dataset(file_path)
