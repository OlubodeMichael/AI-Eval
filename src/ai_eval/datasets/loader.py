import csv
import json
from io import StringIO
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from ai_eval.datasets.models import EvaluationCase

_CSV_LIST_FIELDS = ("context", "expected_behavior")


class DatasetLoadError(Exception):
    """Raised when a dataset cannot be loaded or validated."""


def parse_json_dataset(content: str) -> list[EvaluationCase]:
    """Parse JSON text into validated evaluation cases."""

    try:
        parsed: object = json.loads(content)
    except json.JSONDecodeError as exc:
        raise DatasetLoadError(
            f"Invalid JSON format: {exc}"
        ) from exc

    if not isinstance(parsed, list):
        raise DatasetLoadError(
            "Dataset must be a JSON array of evaluation cases."
        )

    if not parsed:
        raise DatasetLoadError(
            "Dataset must contain at least one evaluation case."
        )

    adapter = TypeAdapter(list[EvaluationCase])

    try:
        return adapter.validate_python(parsed)
    except ValidationError as exc:
        raise DatasetLoadError(
            f"Invalid evaluation case: {exc}"
        ) from exc


def load_json_dataset(path: Path | str) -> list[EvaluationCase]:
    """Read a JSON file and return validated evaluation cases."""

    try:
        content = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetLoadError(
            f"Unable to read dataset file: {exc}"
        ) from exc

    return parse_json_dataset(content)


def parse_csv_dataset(content: str) -> list[EvaluationCase]:
    """Parse CSV text into validated evaluation cases."""

    return _validate_csv_cases(_read_csv_rows(content))


def load_csv_dataset(path: str | Path) -> list[EvaluationCase]:
    """Read a CSV file and return validated evaluation cases."""

    file_path = Path(path)

    try:
        content = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetLoadError(
            f"Could not read CSV file '{file_path}': {exc}"
        ) from exc

    return parse_csv_dataset(content)


def _read_csv_rows(content: str) -> list[dict[str, object]]:
    """Convert CSV text into row dictionaries."""

    rows: list[dict[str, object]] = []

    try:
        reader = csv.DictReader(StringIO(content))
        for row_number, row in enumerate(reader, start=2):
            rows.append(_normalize_csv_row(row, row_number))
    except csv.Error as exc:
        raise DatasetLoadError(
            f"Invalid CSV format: {exc}"
        ) from exc

    return rows


def _normalize_csv_row(
    row: dict[str, str | None],
    row_number: int,
) -> dict[str, object]:
    """Turn one CSV row into data EvaluationCase can validate."""

    normalized: dict[str, object] = {
        key: value
        for key, value in row.items()
        if key is not None
    }

    for field in _CSV_LIST_FIELDS:
        if field not in normalized:
            continue
        normalized[field] = _parse_csv_list_field(
            normalized[field],
            field,
            row_number,
        )

    if not normalized.get("expected_output"):
        normalized.pop("expected_output", None)

    return normalized


def _parse_csv_list_field(
    value: object,
    field: str,
    row_number: int,
) -> object:
    """Parse a list field stored as a JSON array in a CSV cell."""

    if not isinstance(value, str) or not value.strip():
        return []

    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise DatasetLoadError(
            f"Invalid JSON in '{field}' "
            f"at row {row_number}."
        ) from exc


def _validate_csv_cases(
    rows: list[dict[str, object]],
) -> list[EvaluationCase]:
    """Validate CSV rows with the same rules as JSON datasets."""

    if not rows:
        raise DatasetLoadError(
            "CSV dataset must contain at least one test case."
        )

    adapter = TypeAdapter(list[EvaluationCase])

    try:
        return adapter.validate_python(rows)
    except ValidationError as exc:
        raise DatasetLoadError(
            f"CSV dataset validation failed: {exc}"
        ) from exc


def parse_dataset(
    content: str,
    filename: str,
) -> list[EvaluationCase]:
    """Parse dataset text based on its file extension.

    Useful for files uploaded through Streamlit.
    """

    extension = Path(filename).suffix.lower()

    if extension == ".json":
        return parse_json_dataset(content)

    if extension == ".csv":
        return parse_csv_dataset(content)

    raise DatasetLoadError(
        f"Unsupported dataset format: {extension or 'unknown'}. "
        "Supported formats are .json and .csv."
    )


def load_dataset(path: str | Path) -> list[EvaluationCase]:
    """Load a dataset from disk, selecting the parser from its extension."""

    file_path = Path(path)
    extension = file_path.suffix.lower()

    if extension == ".json":
        return load_json_dataset(file_path)

    if extension == ".csv":
        return load_csv_dataset(file_path)

    raise DatasetLoadError(
        f"Unsupported dataset format: {extension or 'unknown'}. "
        "Supported formats are .json and .csv."
    )
