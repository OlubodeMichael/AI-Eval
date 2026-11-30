from ai_eval.benchmarking.judges import evaluate_with_judge
from ai_eval.datasets.models import EvaluationCase

case = EvaluationCase(
    input="When will order #1042 arrive?",
    actual_output=(
        "Your order has shipped and will arrive tomorrow."
    ),
    context=[
        "Order #1042 shipped.",
        "Estimated delivery date unavailable.",
    ],
)

for mode in ("llm", "hybrid", "system_one"):
    result = evaluate_with_judge(
        case=case,
        metric_name="faithfulness",
        mode=mode,
    )
    print("\n" + "=" * 50)
    print(f"Judge mode: {mode}")
    print(result.model_dump_json(indent=2))
