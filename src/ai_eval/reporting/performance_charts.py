"""Plotly chart builders for a performance report.

Every builder returns ``None`` instead of drawing an unknown value as zero.
Cost and token charts include only provider/model groups whose values are
fully observed. These builders do not import Streamlit.
"""

import plotly.graph_objects as go

from ai_eval.reporting.performance import (
    MetricQuality,
    ModelPerformance,
    PerformanceReport,
)

AVG_COLOR = "#7C9CFF"
P95_COLOR = "#E5AC4F"
INPUT_COLOR = "#3E8A7E"
OUTPUT_COLOR = "#B48CF2"
POINT_COLOR = "#19A783"
GRID_COLOR = "rgba(139,148,158,0.15)"
CHART_HEIGHT = 300


def model_label(provider: str | None, model_name: str | None) -> str:
    """Name a provider/model pair, marking unknown parts explicitly."""

    return f"{provider or 'unknown provider'} / {model_name or 'unknown model'}"


def latency_by_model_chart(report: PerformanceReport) -> go.Figure | None:
    """Average and P95 application latency for groups with measurements."""

    rows = [item for item in report.models if item.latency.count > 0]
    if not rows:
        return None
    labels = [_label(item) for item in rows]
    fig = go.Figure([
        go.Bar(
            name="Average",
            x=labels,
            y=[item.latency.avg_ms for item in rows],
            marker_color=AVG_COLOR,
            hovertemplate="%{x}<br>Average %{y:.1f} ms<extra></extra>",
        ),
        go.Bar(
            name="P95",
            x=labels,
            y=[item.latency.p95_ms for item in rows],
            marker_color=P95_COLOR,
            hovertemplate="%{x}<br>P95 %{y:.1f} ms<extra></extra>",
        ),
    ])
    fig.update_layout(title="Application latency by model", barmode="group")
    fig.update_yaxes(title="Milliseconds")
    return _style(fig)


def cost_per_request_chart(report: PerformanceReport) -> go.Figure | None:
    """Per-request application cost, only for fully priced groups."""

    rows = [item for item in report.models if item.cost_per_request_usd is not None]
    if not rows:
        return None
    fig = go.Figure(go.Bar(
        x=[_label(item) for item in rows],
        y=[float(item.cost_per_request_usd or 0) for item in rows],
        marker_color=AVG_COLOR,
        hovertemplate="%{x}<br>$%{y:.6f} per request<extra></extra>",
    ))
    fig.update_layout(title="Application cost per request (fully priced models)")
    fig.update_yaxes(title="USD per request", tickformat="$.6f")
    return _style(fig)


def token_usage_chart(report: PerformanceReport) -> go.Figure | None:
    """Average input/output tokens, only when both are fully observed."""

    rows = [
        item
        for item in report.models
        if item.avg_input_tokens is not None and item.avg_output_tokens is not None
    ]
    if not rows:
        return None
    labels = [_label(item) for item in rows]
    fig = go.Figure([
        go.Bar(
            name="Input",
            x=labels,
            y=[item.avg_input_tokens for item in rows],
            marker_color=INPUT_COLOR,
        ),
        go.Bar(
            name="Output",
            x=labels,
            y=[item.avg_output_tokens for item in rows],
            marker_color=OUTPUT_COLOR,
        ),
    ])
    fig.update_layout(title="Average tokens per request", barmode="group")
    fig.update_yaxes(title="Tokens")
    return _style(fig)


def quality_vs_cost_chart(
    report: PerformanceReport,
    metric: str,
) -> go.Figure | None:
    """Pass rate for one metric against per-request cost.

    Only fully priced provider/model groups with completed results for the
    chosen metric are drawn. Metrics are never averaged together.
    """

    costs = {
        (item.provider, item.model_name): item.cost_per_request_usd
        for item in report.models
        if item.cost_per_request_usd is not None
    }
    points = [
        (item, costs[(item.provider, item.model_name)])
        for item in report.quality_by_metric
        if item.metric == metric
        and item.pass_rate is not None
        and (item.provider, item.model_name) in costs
    ]
    if not points:
        return None
    fig = go.Figure(go.Scatter(
        x=[float(cost) for _item, cost in points],
        y=[(item.pass_rate or 0) * 100 for item, _cost in points],
        mode="markers+text",
        text=[_quality_label(item) for item, _cost in points],
        textposition="top center",
        marker={"size": 14, "color": POINT_COLOR},
        customdata=[item.completed for item, _cost in points],
        hovertemplate=(
            "%{text}<br>Pass rate %{y:.1f}% of %{customdata} completed"
            "<br>$%{x:.6f} per request<extra></extra>"
        ),
    ))
    fig.update_layout(title=f"Quality vs cost · {metric}")
    fig.update_xaxes(title="USD per request", tickformat="$.6f")
    fig.update_yaxes(title="Completed pass rate %", range=[0, 105])
    return _style(fig)


def _label(item: ModelPerformance) -> str:
    """Axis label for one model group."""

    return model_label(item.provider, item.model_name)


def _quality_label(item: MetricQuality) -> str:
    """Point label for one model group."""

    return model_label(item.provider, item.model_name)


def _style(fig: go.Figure) -> go.Figure:
    """Apply a compact, transparent frame that fits the dashboard."""

    fig.update_layout(
        height=CHART_HEIGHT,
        margin={"l": 12, "r": 12, "t": 40, "b": 12},
        font={"size": 11},
        title={"x": 0, "xanchor": "left", "font": {"size": 13}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "y": -0.15, "x": 0},
        bargap=0.4,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False)
    return fig
