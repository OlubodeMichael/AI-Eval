from pathlib import Path

from pydantic import ValidationError

from ai_eval.reporting.models import EvaluationRun


class ReportStorageError(Exception):
    """Raised when an evaluation run cannot be saved or loaded."""


def save_evaluation_run(
    run: EvaluationRun,
    path: str | Path,
) -> Path:
    """Save a complete evaluation run as JSON."""

    destination = Path(path)

    try:
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        destination.write_text(
            run.model_dump_json(indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        raise ReportStorageError(
            "Unable to save the evaluation run."
        ) from exc

    return destination


def load_evaluation_run(path: str | Path) -> EvaluationRun:
    """Load and validate a previously saved evaluation run."""

    source = Path(path)

    try:
        content = source.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ReportStorageError(
            "Unable to read the evaluation run."
        ) from exc

    try:
        return EvaluationRun.model_validate_json(content)
    except ValidationError as exc:
        raise ReportStorageError(
            "Saved evaluation run contains invalid "
            "or unsupported data."
        ) from exc
