from ai_eval.datasets.models import EvaluationCase
from ai_eval.evaluators.deepeval_adapter import (
    evaluate_faithfulness,
)

unfaithful_case = EvaluationCase(
    input="When will order #1042 arrive?",
    actual_output=(
        "Your order has shipped and will arrive tomorrow."
    ),
    context=[
        "Order #1042 shipped.",
        "Estimated delivery date unavailable.",
    ],
)

faithful_case = EvaluationCase(
    input="When will order #1042 arrive?",
    actual_output=(
        "Your order has shipped, but an estimated "
        "delivery date is not available yet."
    ),
    context=[
        "Order #1042 shipped.",
        "Estimated delivery date unavailable.",
    ],
)

for case in [unfaithful_case, faithful_case]:
    result = evaluate_faithfulness(case)
    print(result.model_dump_json(indent=2))
