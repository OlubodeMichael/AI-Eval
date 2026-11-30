"""Plotly charts built only from real evaluation results."""

from collections.abc import Sequence

import plotly.graph_objects as go

CHART_HEIGHT = 360
OUTCOME_COLORS = {
    "Passed": "#3DDC97",
    "Failed": "#F07167",
    "Skipped": "#8B9CB3",
    "Errors": "#E0A106",
}
REGRESSION_COLORS = ("#F07167", "#3DDC97", "#7C9CFF", "#8B9CB3")
BAR_COLOR = "#7C9CFF"
LINE_COLOR = "#7C9CFF"


def outcome_donut(counts: dict[str, int]) -> go.Figure | None:
    """Draw a donut of outcome counts that actually occurred."""

    labels = [label for label, count in counts.items() if count > 0]
    values = [counts[label] for label in labels]
    if not values:
        return None
    figure = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker={"colors": [OUTCOME_COLORS[label] for label in labels]},
                sort=False,
            )
        ]
    )
    return _apply_layout(figure, "Outcome mix")


def metric_score_bars(
    averages: Sequence[tuple[str, float]],
) -> go.Figure | None:
    """Draw average completed scores for each metric."""

    if not averages:
        return None
    labels = [metric for metric, _score in averages]
    scores = [score for _metric, score in averages]
    figure = go.Figure(
        data=[go.Bar(x=labels, y=scores, marker={"color": BAR_COLOR})]
    )
    figure.update_yaxes(range=[0, 1], title="Average score")
    return _apply_layout(figure, "Metric performance")


def regression_bars(summary: dict[str, int]) -> go.Figure | None:
    """Draw the distribution of a completed regression comparison."""

    labels = ("Regressions", "Improved", "Unchanged", "Inconclusive")
    keys = ("regressions", "improvements", "unchanged", "inconclusive")
    values = [summary[key] for key in keys]
    if sum(values) == 0:
        return None
    figure = go.Figure(
        data=[
            go.Bar(
                x=list(labels),
                y=values,
                marker={"color": list(REGRESSION_COLORS)},
            )
        ]
    )
    figure.update_yaxes(title="Comparisons")
    return _apply_layout(figure, "Regression distribution")


def agreement_bars(
    rates: Sequence[tuple[str, float]],
) -> go.Figure | None:
    """Draw agreement with human labels for completed judge modes."""

    if not rates:
        return None
    labels = [mode for mode, _rate in rates]
    values = [rate for _mode, rate in rates]
    figure = go.Figure(
        data=[go.Bar(x=labels, y=values, marker={"color": BAR_COLOR})]
    )
    figure.update_yaxes(range=[0, 100], title="Agreement %")
    return _apply_layout(figure, "Judge agreement")


def history_line(
    points: Sequence[tuple[str, float]],
) -> go.Figure | None:
    """Draw completed pass rates across comparable versions."""

    if len(points) < 2:
        return None
    versions = [version for version, _rate in points]
    rates = [rate for _version, rate in points]
    figure = go.Figure(
        data=[
            go.Scatter(
                x=versions,
                y=rates,
                mode="lines+markers",
                line={"color": LINE_COLOR, "width": 3},
                marker={"size": 10},
            )
        ]
    )
    figure.update_yaxes(range=[0, 100], title="Completed pass rate %")
    return _apply_layout(figure, "Pass rate by version")


def _apply_layout(figure: go.Figure, title: str) -> go.Figure:
    """Apply the shared dark chart frame."""

    figure.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=CHART_HEIGHT,
        margin={"l": 24, "r": 24, "t": 56, "b": 24},
    )
    return figure
