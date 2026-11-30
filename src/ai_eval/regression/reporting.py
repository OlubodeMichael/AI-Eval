import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ai_eval.regression.models import RegressionChange
from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.storage import ReportStorageError


def summarize_regressions(
    changes: Sequence[RegressionChange],
) -> dict[str, int]:
    """Count the outcomes of a regression comparison."""

    counts = Counter(
        change.classification for change in changes
    )
    return {
        "total_comparisons": len(changes),
        "regressions": counts["regression"],
        "improvements": counts["improvement"],
        "unchanged": counts["unchanged"],
        "inconclusive": counts["inconclusive"],
    }


def export_regression_report(
    baseline: EvaluationRun,
    candidate: EvaluationRun,
    changes: Sequence[RegressionChange],
    path: str | Path,
) -> Path:
    """Export a complete regression comparison as JSON."""

    destination = Path(path)
    report = {
        "baseline_run_id": baseline.run_id,
        "candidate_run_id": candidate.run_id,
        "baseline_app_version": baseline.app_version,
        "candidate_app_version": candidate.app_version,
        "summary": summarize_regressions(changes),
        "changes": [
            change.model_dump(mode="json")
            for change in changes
        ],
    }

    try:
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        destination.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        raise ReportStorageError(
            "Unable to export the regression report."
        ) from exc

    return destination
