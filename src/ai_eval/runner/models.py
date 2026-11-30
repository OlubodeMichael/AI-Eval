from pydantic import BaseModel, ConfigDict, Field

from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import EvaluationResult


class CaseEvaluation(BaseModel):
    """
    Groups an evaluation test case with its results.

    One test case can produce multiple evaluation results.
    """

    model_config = ConfigDict(extra="forbid")

    case: EvaluationCase = Field(
        ...,
        description="The original evaluation test case.",
    )

    results: list[EvaluationResult] = Field(
        default_factory=list,
        description="Results produced by evaluation metrics.",
    )
