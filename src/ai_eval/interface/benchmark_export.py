"""CSV export for judge benchmark predictions."""

import csv
from io import StringIO

from ai_eval.benchmarking.runner import BenchmarkPrediction

CSV_FIELDS = (
    "case_id",
    "mode",
    "human_label",
    "status",
    "score",
    "matches_human",
    "latency_ms",
    "reason",
)


def prediction_csv(predictions: list[BenchmarkPrediction]) -> bytes:
    """Serialize benchmark predictions as CSV text."""

    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS)
    writer.writeheader()
    for prediction in predictions:
        writer.writerow(_prediction_row(prediction))
    return buffer.getvalue().encode()


def _prediction_row(
    prediction: BenchmarkPrediction,
) -> dict[str, object]:
    """Convert one prediction into a CSV row."""

    score = "" if prediction.score is None else prediction.score
    return {
        "case_id": prediction.case_id,
        "mode": prediction.mode,
        "human_label": prediction.human_label,
        "status": prediction.status.value,
        "score": score,
        "matches_human": prediction.matches_human,
        "latency_ms": prediction.latency_ms,
        "reason": prediction.reason,
    }
