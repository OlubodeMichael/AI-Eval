from typing import Literal

from pydantic import BaseModel, ConfigDict

from ai_eval.evaluators.models import EvaluationStatus

Classification = Literal[
    "regression",
    "improvement",
    "unchanged",
    "inconclusive",
]


class RegressionChange(BaseModel):
    """A comparison between two evaluation results."""

    model_config = ConfigDict(extra="forbid")

    case_index: int
    input: str
    metric: str
    classification: Classification
    baseline_status: EvaluationStatus | None
    candidate_status: EvaluationStatus | None
    baseline_score: float | None
    candidate_score: float | None
    score_delta: float | None
    reason: str
