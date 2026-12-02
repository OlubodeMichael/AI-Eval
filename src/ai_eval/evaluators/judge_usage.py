"""Record the tokens a DeepEval judge actually used.

DeepEval's OpenAI model passes the provider-reported ``prompt_tokens`` and
``completion_tokens`` of every completion to ``calculate_cost``. This
subclass adds them up, so one metric that calls the judge several times
reports its full usage. Nothing is estimated from text.
"""

from threading import Lock

from deepeval.models.llms.openai_model import OpenAIModel

from ai_eval.evaluators.models import EvaluationResult
from ai_eval.telemetry.models import JudgeTelemetry, TokenUsage

JUDGE_PROVIDER = "openai"


class UsageTrackingOpenAIModel(OpenAIModel):
    """An OpenAI judge model that totals reported token usage."""

    def __init__(self, model: str, **kwargs: object) -> None:
        # DeepEval builds the client inside OpenAIModel.__init__. Token
        # accounting and mocked metrics never call the provider, so a missing
        # key is allowed until a completion is requested.
        self._defer_missing_key = True
        super().__init__(model=model, **kwargs)
        self._defer_missing_key = False
        self.judge_model_name = model
        self._usage_lock = Lock()
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.complete = True

    def load_model(self, async_mode: bool = False) -> object | None:
        """Build the client, unless construction is still waiting for a key."""

        if self.api_key is None and self._defer_missing_key:
            return None
        return super().load_model(async_mode=async_mode)

    def calculate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        audio_input_tokens: int = 0,
    ):
        """Count the reported tokens, then let DeepEval price them."""

        with self._usage_lock:
            self.calls += 1
            if not (isinstance(input_tokens, int) and isinstance(output_tokens, int)):
                self.complete = False
                return None
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
        return super().calculate_cost(input_tokens, output_tokens, audio_input_tokens)

    def usage(self) -> TokenUsage | None:
        """Return summed usage, or None when any call did not report it."""

        if self.calls == 0 or not self.complete:
            return None
        return TokenUsage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.input_tokens + self.output_tokens,
        )


def with_judge_model_usage(
    result: EvaluationResult,
    model: UsageTrackingOpenAIModel,
) -> EvaluationResult:
    """Attach the judge's provider, model, and reported usage to a result."""

    current = result.judge_telemetry or JudgeTelemetry()
    telemetry = current.model_copy(update={
        "provider": JUDGE_PROVIDER,
        "model_name": model.judge_model_name,
        "usage": model.usage(),
    })
    return result.model_copy(update={"judge_telemetry": telemetry})
