from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deterministic import evaluate_exact_match
from ai_eval.interface.analytics_data import metric_averages, outcome_counts
from ai_eval.interface.charts import (
    history_line,
    metric_score_bars,
    outcome_donut,
    regression_bars,
)
from ai_eval.interface.history import history_series
from ai_eval.reporting.models import EvaluationRun
from ai_eval.reporting.summary import summarize_evaluations
from ai_eval.runner.engine import run_evaluations


def make_run(
    version: str,
    output: str,
    input_text: str = "What is Python?",
) -> EvaluationRun:
    """Create one exact-match run."""

    cases = [
        EvaluationCase(
            input=input_text,
            actual_output=output,
            expected_output="A programming language.",
        )
    ]
    return EvaluationRun(
        app_version=version,
        records=run_evaluations(cases, [evaluate_exact_match]),
    )


def test_outcome_donut_uses_only_present_outcomes() -> None:
    """A donut omits outcome categories that did not occur."""

    run = make_run("v1.0.0", "A programming language.")
    summary = summarize_evaluations(run.records)
    figure = outcome_donut(outcome_counts(summary))

    assert figure is not None
    assert figure.data[0].labels == ("Passed",)
    assert outcome_donut({"Passed": 0, "Failed": 0}) is None


def test_metric_bars_ignore_missing_scores() -> None:
    """Skipped checks do not change the average score."""

    passed = make_run("v1.0.0", "A programming language.")
    skipped_case = EvaluationCase(
        input="What is Python?",
        actual_output="A programming language.",
    )
    skipped = EvaluationRun(
        app_version="v1.0.1",
        records=run_evaluations([skipped_case], [evaluate_exact_match]),
    )
    averages = metric_averages([*passed.records, *skipped.records])

    assert averages == [("exact_match", 1.0)]
    assert metric_score_bars(averages) is not None
    assert metric_score_bars([]) is None


def test_regression_bars_require_comparisons() -> None:
    """An empty comparison does not draw a bar chart."""

    assert regression_bars(
        {
            "regressions": 1,
            "improvements": 0,
            "unchanged": 0,
            "inconclusive": 0,
        }
    ) is not None
    assert regression_bars(
        {
            "regressions": 0,
            "improvements": 0,
            "unchanged": 0,
            "inconclusive": 0,
        }
    ) is None


def test_history_line_keeps_comparable_versions() -> None:
    """The line includes matching versions and explains the other runs."""

    baseline = make_run("v1.0.0", "A programming language.")
    candidate = make_run("v1.1.0", "A database.")
    other = make_run("v9.0.0", "A programming language.", "What is Java?")
    points, notes = history_series(
        [baseline, candidate, other],
        baseline.run_id,
    )

    assert [point.label for point in points] == ["v1.0.0", "v1.1.0"]
    assert points[0].pass_rate_percent == 100
    assert points[1].pass_rate_percent == 0
    assert history_line(
        [(point.label, point.pass_rate_percent) for point in points]
    ) is not None
    assert any("v9.0.0" in note for note in notes)
    assert history_line([("v1.0.0", 100)]) is None
