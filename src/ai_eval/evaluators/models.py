
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai_eval.telemetry.models import JudgeTelemetry


class EvaluationStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    ERROR = "error"


class EvaluationResult(BaseModel):
    """
    Represents the outcome of a single evaluation metric
    applied to an AI application's response.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    metric: str = Field(
        ...,
        min_length=1,
        description="Name of the evaluation metric.",
    )

    score: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Normalized evaluation score between 0 and 1.",
    )

    threshold: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Minimum score required to pass, if applicable.",
    )

    status: EvaluationStatus = Field(
        ...,
        description="Outcome of the evaluation.",
    )

    reason: str = Field(
        ...,
        min_length=1,
        description="Explanation of the evaluation outcome.",
    )

    judge_telemetry: JudgeTelemetry | None = Field(
        default=None,
        description=(
            "Performance data for the judge call that produced this result."
        ),
    )

    @model_validator(mode="after")
    def validate_result(self):
        if self.status in {
            EvaluationStatus.PASSED,
            EvaluationStatus.FAILED,
        } and self.score is None:
            raise ValueError(
                "Passed or failed evaluations must have a score."
            )

        if self.status in {
            EvaluationStatus.SKIPPED,
            EvaluationStatus.ERROR,
        } and self.score is not None:
            raise ValueError(
                "Skipped or errored evaluations cannot have a score."
            )

        return self
