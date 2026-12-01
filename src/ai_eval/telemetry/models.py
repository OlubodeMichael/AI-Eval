"""Telemetry records for application requests and judge calls.

Application measurements and judge measurements are separate operations.
They stay on separate models so their latency, tokens, and cost are never
combined by accident. Missing measurements stay unknown instead of zero.
"""

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TelemetryBase(BaseModel):
    """Shared validation for latency, token, and cost records."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


class TokenUsage(TelemetryBase):
    """Token counts for one model call."""

    input_tokens: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )
    output_tokens: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )
    total_tokens: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )


class CostRecord(TelemetryBase):
    """A reported or estimated charge in US dollars."""

    amount_usd: Decimal = Field(
        ge=0,
        allow_inf_nan=False,
    )
    source: Literal["provider_reported", "estimated"]
    currency: Literal["USD"] = "USD"
    pricing_version: str | None = None


class ApplicationTelemetry(TelemetryBase):
    """Performance data for the application request under test."""

    source: (
        Literal["http_api", "langfuse", "dataset", "manual"] | None
    ) = None
    provider: str | None = None
    model_name: str | None = None
    latency_ms: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    usage: TokenUsage | None = None
    cost: CostRecord | None = None
    request_id: str | None = None
    trace_id: str | None = None


class JudgeTelemetry(TelemetryBase):
    """Performance data for one judge call."""

    model_name: str | None = None
    provider: str | None = None
    latency_ms: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    usage: TokenUsage | None = None
    cost: CostRecord | None = None
