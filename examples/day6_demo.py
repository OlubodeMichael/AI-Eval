"""Print an illustrative Day 6 performance report. Rates are fictional.

Run with: PYTHONPATH=src uv run python -m examples.day6_demo
"""

import json
from datetime import date
from pathlib import Path

from pydantic import TypeAdapter

from ai_eval.reporting.performance import build_performance_report
from ai_eval.reporting.performance_export import export_performance_csv
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.pricing import PricingRegistry

_ROOT = Path(__file__).resolve().parents[1]
_REQUEST = _ROOT / "config" / "performance_summary_request.example.json"


def main() -> None:
    """Summarize the example request the same way the API route does."""

    body = json.loads(_REQUEST.read_text())
    records = TypeAdapter(list[CaseEvaluation]).validate_python(body["records"])
    registry = PricingRegistry.model_validate(body["pricing"])
    _enriched, report = build_performance_report(
        records,
        pricing_as_of=date.fromisoformat(body["pricing_as_of"]),
        pricing=registry,
    )
    print("Completed metric pass rate:", report.quality.completed_pass_rate)
    print("Application P95 latency ms:", report.latency.application.p95_ms)
    print("Application known cost USD:", report.costs.application.known_subtotal_usd)
    print("Judge known cost USD:", report.costs.judges.known_subtotal_usd)
    for item in report.models:
        print(
            f"  {item.provider} / {item.model_name}: "
            f"{item.cost_per_request_usd} USD per request"
        )
    print()
    print(export_performance_csv(report))


if __name__ == "__main__":
    main()
