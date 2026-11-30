import json
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from ai_eval.benchmarking.models import BenchmarkExample


class BenchmarkLoadError(Exception):
    """Raised when a benchmark cannot be loaded."""


def load_benchmark(path: str | Path) -> list[BenchmarkExample]:
    """Load and validate a human-labeled benchmark."""

    data = _read_benchmark_data(path)
    examples = _validate_benchmark_examples(data)
    _require_unique_case_ids(examples)
    return examples


def _read_benchmark_data(path: str | Path) -> list[object]:
    """Read a benchmark file into a non-empty JSON array."""

    try:
        content = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise BenchmarkLoadError(
            "Unable to read the benchmark file."
        ) from exc

    try:
        data: object = json.loads(content)
    except json.JSONDecodeError as exc:
        raise BenchmarkLoadError(
            "Benchmark file contains invalid JSON."
        ) from exc

    if not isinstance(data, list) or not data:
        raise BenchmarkLoadError(
            "Benchmark must be a non-empty JSON array."
        )

    return data


def _validate_benchmark_examples(
    data: list[object],
) -> list[BenchmarkExample]:
    """Validate every benchmark example, including its nested case."""

    adapter = TypeAdapter(list[BenchmarkExample])

    try:
        return adapter.validate_python(data)
    except ValidationError as exc:
        raise BenchmarkLoadError(
            "Benchmark contains an invalid example."
        ) from exc


def _require_unique_case_ids(
    examples: list[BenchmarkExample],
) -> None:
    """Reject a benchmark that repeats a case ID."""

    case_ids = [example.case_id for example in examples]
    if len(case_ids) != len(set(case_ids)):
        raise BenchmarkLoadError(
            "Benchmark case IDs must be unique."
        )
