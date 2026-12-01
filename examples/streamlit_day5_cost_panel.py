"""Optional cost panel for an existing Streamlit dashboard.

The caller supplies the price list and the date of the run. This panel
does not replace the dashboard or fetch live provider rates.
"""

from collections.abc import Sequence
from datetime import date
from decimal import Decimal

import streamlit as st

from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.cost import (
    CaseCost,
    CostCoverage,
    CostReport,
    ModelCost,
    attach_cost_estimates,
    build_cost_report,
)
from ai_eval.telemetry.pricing import PricingRegistry


def render_day5_cost_panel(
    records: Sequence[CaseEvaluation],
    registry: PricingRegistry,
    as_of: date,
    default_application_provider: str | None = None,
) -> tuple[list[CaseEvaluation], CostReport]:
    """Show cost coverage and return records with estimates attached."""

    enriched = attach_cost_estimates(
        records,
        registry,
        as_of,
        default_application_provider,
    )
    report = build_cost_report(enriched, as_of)
    st.subheader("API cost")
    _summary(report)
    _model_breakdown(report)
    _case_breakdown(report)
    st.download_button(
        "Cost JSON",
        data=report.model_dump_json(indent=2),
        file_name="ai_eval_cost.json",
        mime="application/json",
        key="day5_cost_download",
    )
    return enriched, report


def _summary(report: CostReport) -> None:
    """Show application, judge, and combined coverage."""

    application, judges = st.columns(2)
    with application:
        st.markdown("**Application**")
        _coverage(report.application)
    with judges:
        st.markdown("**Judges**")
        _coverage(report.judges)
    st.caption(
        "Known subtotal "
        f"{_money(report.combined.known_subtotal_usd)} from "
        f"{report.combined.priced_operations} of {report.combined.requests} "
        "operations. Full total "
        f"{_money(report.combined.complete_total_usd)}."
    )


def _coverage(coverage: CostCoverage) -> None:
    """Show one side's known subtotal and where those amounts came from."""

    st.caption(
        "Known subtotal "
        f"{_money(coverage.known_subtotal_usd)} from "
        f"{coverage.priced_operations} of {coverage.requests} requests"
    )
    st.caption(
        f"Provider-reported {coverage.provider_reported}; "
        f"estimated {coverage.estimated}"
    )


def _model_breakdown(report: CostReport) -> None:
    """Show costs grouped by provider, model, and role."""

    rows = [_model_row(item) for item in report.by_model]
    if not rows:
        st.caption("No model cost breakdown is available.")
        return
    st.dataframe(rows, hide_index=True, width="stretch")


def _model_row(item: ModelCost) -> dict[str, str]:
    """Render one provider and model without combining roles."""

    coverage = item.coverage
    return {
        "Role": item.role,
        "Provider": item.provider if item.provider else "unavailable",
        "Model": item.model_name if item.model_name else "unavailable",
        "Requests": str(coverage.requests),
        "Priced": str(coverage.priced_operations),
        "Known subtotal": _money(coverage.known_subtotal_usd),
    }


def _case_breakdown(report: CostReport) -> None:
    """Show per-case costs, including operations that have no price."""

    if not report.by_case:
        return
    st.dataframe(
        [_case_row(item) for item in report.by_case],
        hide_index=True,
        width="stretch",
    )


def _case_row(item: CaseCost) -> dict[str, str]:
    """Render one case as separate application and judge subtotals."""

    return {
        "Case": str(item.index),
        "Application cost": _money(item.application.known_subtotal_usd),
        "Application coverage": _fraction(item.application),
        "Judge cost": _money(item.judges.known_subtotal_usd),
        "Judge coverage": _fraction(item.judges),
    }


def _fraction(coverage: CostCoverage) -> str:
    """Render how many operations in a group have a cost."""

    return f"{coverage.priced_operations} of {coverage.requests}"


def _money(amount: Decimal | None) -> str:
    """Render a known USD amount to six decimal places."""

    if amount is None:
        return "unavailable"
    return f"{amount:.6f}"
