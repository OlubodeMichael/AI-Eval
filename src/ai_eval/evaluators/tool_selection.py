"""Tool selection as a regular AI Eval metric.

Tool calls are not part of EvaluationCase, so the evaluator is built with
the imported trace evidence and a developer-supplied allowed-tools rule.
Without either, the result is SKIPPED with a reason; the metric never
guesses which tool was correct.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence

from ai_eval.adapters.langfuse_adapter import check_tool_selection
from ai_eval.adapters.langfuse_models import ToolCall, ToolSelectionStatus
from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.models import EvaluationResult, EvaluationStatus

TOOL_SELECTION_METRIC = "tool_selection"
NO_EVIDENCE_REASON = (
    "No tool evidence for this case. Import it from Langfuse with "
    "instrumented TOOL spans to check tool selection."
)
NO_RULE_REASON = "No allowed-tools rule was supplied."
EvidenceKey = tuple[str, str]
ToolEvidence = Mapping[EvidenceKey, Sequence[ToolCall]]


def evidence_key(case: EvaluationCase) -> EvidenceKey:
    """Match a case to its trace by its input and actual output."""

    return case.input, case.actual_output


def make_tool_selection_evaluator(
    evidence: ToolEvidence,
    allowed_tools: Iterable[str],
) -> Callable[[EvaluationCase], EvaluationResult]:
    """Return an evaluator bound to imported tool calls and a rule."""

    allowed = [name.strip() for name in allowed_tools if name.strip()]

    def evaluate_tool_selection(case: EvaluationCase) -> EvaluationResult:
        calls = evidence.get(evidence_key(case))
        if calls is None:
            return _skipped(NO_EVIDENCE_REASON)
        if not allowed:
            return _skipped(NO_RULE_REASON)
        check = check_tool_selection(calls, allowed)
        passed = check.status == ToolSelectionStatus.PASSED
        return EvaluationResult(
            metric=TOOL_SELECTION_METRIC,
            score=1.0 if passed else 0.0,
            threshold=1.0,
            status=EvaluationStatus.PASSED if passed else EvaluationStatus.FAILED,
            reason=check.explanation,
        )

    return evaluate_tool_selection


def _skipped(reason: str) -> EvaluationResult:
    return EvaluationResult(
        metric=TOOL_SELECTION_METRIC,
        status=EvaluationStatus.SKIPPED,
        reason=reason,
    )
