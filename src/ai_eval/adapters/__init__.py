"""Input adapters that capture application outputs for evaluation."""

from ai_eval.adapters.http_adapter import (
    CapturedApplicationOutput,
    HttpCollectRequest,
    HttpCollectResponse,
    attach_application_telemetry,
    collect_outputs,
)

__all__ = [
    "CapturedApplicationOutput",
    "HttpCollectRequest",
    "HttpCollectResponse",
    "attach_application_telemetry",
    "collect_outputs",
]
