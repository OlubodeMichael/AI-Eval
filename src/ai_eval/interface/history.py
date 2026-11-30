"""Comparable-run selection for the history chart."""

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.summary import summarize_evaluations


@dataclass(frozen=True)
class HistoryPoint:
    """One completed pass rate on the history chart."""

    label: str
    pass_rate_percent: float
    created_at: datetime


def history_series(
    runs: Sequence[EvaluationRun],
    active_run_id: str | None,
) -> tuple[list[HistoryPoint], list[str]]:
    """Select comparable runs and explain the ones left off the chart."""

    if not runs:
        return [], []
    grouped = _group_runs(runs)
    chosen = _preferred_group(grouped, active_run_id)
    chosen_ids = {run.run_id for run in chosen}
    points = _points_for(chosen)
    notes = [
        _exclusion_note(run)
        for run in runs
        if run.run_id not in chosen_ids
    ]
    notes.extend(_incomplete_notes(chosen, points))
    return points, [note for note in notes if note]


def _group_runs(
    runs: Sequence[EvaluationRun],
) -> dict[tuple[str, ...], list[EvaluationRun]]:
    """Group runs that share cases and metric names."""

    grouped: dict[tuple[str, ...], list[EvaluationRun]] = defaultdict(list)
    for run in runs:
        grouped[_identity(run)].append(run)
    return grouped


def _preferred_group(
    grouped: dict[tuple[str, ...], list[EvaluationRun]],
    active_run_id: str | None,
) -> list[EvaluationRun]:
    """Prefer the group that contains the active run."""

    for runs in grouped.values():
        if any(run.run_id == active_run_id for run in runs):
            return runs
    return max(grouped.values(), key=len)


def _points_for(runs: Sequence[EvaluationRun]) -> list[HistoryPoint]:
    """Build chart points for runs that completed at least one check."""

    ordered = sorted(runs, key=lambda run: run.created_at)
    version_counts: dict[str, int] = defaultdict(int)
    for run in ordered:
        version_counts[run.app_version] += 1
    points: list[HistoryPoint] = []
    for run in ordered:
        rate = summarize_evaluations(run.records)["pass_rate"]
        if rate is None:
            continue
        points.append(
            HistoryPoint(
                label=_version_label(run, version_counts),
                pass_rate_percent=round(rate * 100, 2),
                created_at=run.created_at,
            )
        )
    return points


def _identity(run: EvaluationRun) -> tuple[str, ...]:
    """Identify a run by its cases and metrics, ignoring responses."""

    cases = [
        json.dumps(
            record.case.model_dump(
                mode="json",
                exclude={"actual_output"},
            ),
            sort_keys=True,
        )
        for record in run.records
    ]
    metrics = [
        result.metric
        for record in run.records
        for result in record.results
    ]
    return (json.dumps(cases), json.dumps(metrics))


def _version_label(
    run: EvaluationRun,
    version_counts: dict[str, int],
) -> str:
    """Keep repeated versions distinguishable on the axis."""

    if version_counts[run.app_version] == 1:
        return run.app_version
    stamp = run.created_at.strftime("%m-%d %H:%M")
    return f"{run.app_version} · {stamp}"


def _exclusion_note(run: EvaluationRun) -> str:
    """Explain why a run is not on the comparable line."""

    return (
        f"{run.app_version} uses different cases or metrics, "
        "so it was left off the chart."
    )


def _incomplete_notes(
    runs: Sequence[EvaluationRun],
    points: Sequence[HistoryPoint],
) -> list[str]:
    """Explain comparable runs that have no completed checks."""

    if len(points) == len(runs):
        return []
    return [
        f"{run.app_version} has no completed checks."
        for run in runs
        if summarize_evaluations(run.records)["pass_rate"] is None
    ]
