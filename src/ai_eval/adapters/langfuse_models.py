"""Request and response models for the Langfuse trace importer.

Langfuse is a trace source only. Nothing here calls a judge or uses
Langfuse evaluation, dataset, or scoring APIs.
"""

import os
from datetime import UTC, datetime, timedelta
from enum import Enum
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from ai_eval.datasets.models import EvaluationCase
from ai_eval.telemetry.models import ApplicationTelemetry

MAX_WINDOW = timedelta(days=31)
MAX_PREVIEW_LIMIT = 100
MAX_IMPORT_ROOTS = 20
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class LangfuseConfigError(Exception):
    """Raised when the server's Langfuse configuration is missing or unsafe."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class LangfuseSettings(BaseModel):
    """Server-side configuration. Never accepted from a request body."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    host: str
    public_key: str = Field(min_length=1)
    secret_key: SecretStr
    access_key: SecretStr
    allow_insecure_http: bool = False
    timeout_seconds: float = Field(default=30, gt=0, le=120)

    @model_validator(mode="after")
    def require_safe_host(self) -> "LangfuseSettings":
        """Require HTTPS, except a local host or an explicit dev override."""

        parts = urlsplit(self.host)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("LANGFUSE_HOST must be an absolute http or https URL.")
        if parts.scheme == "http" and not (
            parts.hostname in _LOCAL_HOSTS or self.allow_insecure_http
        ):
            raise ValueError(
                "LANGFUSE_HOST must use HTTPS. Plain HTTP is allowed only for "
                "localhost or with LANGFUSE_ALLOW_INSECURE_HTTP=true."
            )
        self.host = self.host.rstrip("/")
        return self

    @classmethod
    def from_env(cls) -> "LangfuseSettings":
        """Read settings from the server environment."""

        values = {
            "host": os.environ.get("LANGFUSE_HOST", "").strip(),
            "public_key": os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip(),
            "secret_key": os.environ.get("LANGFUSE_SECRET_KEY", "").strip(),
            "access_key": os.environ.get("AI_EVAL_ACCESS_KEY", "").strip(),
            "allow_insecure_http": os.environ.get(
                "LANGFUSE_ALLOW_INSECURE_HTTP", ""
            ).strip().lower() == "true",
        }
        missing = [
            name
            for name, key in (
                ("LANGFUSE_HOST", "host"),
                ("LANGFUSE_PUBLIC_KEY", "public_key"),
                ("LANGFUSE_SECRET_KEY", "secret_key"),
                ("AI_EVAL_ACCESS_KEY", "access_key"),
            )
            if not values[key]
        ]
        if missing:
            raise LangfuseConfigError(
                "The Langfuse importer is not configured. Set " + ", ".join(missing) + "."
            )
        try:
            return cls.model_validate(values)
        except ValueError as exc:
            raise LangfuseConfigError(_first_message(exc)) from exc


class TimeWindow(BaseModel):
    """A required, bounded start-time window, in UTC."""

    model_config = ConfigDict(extra="forbid")

    from_start_time: datetime
    to_start_time: datetime

    @field_validator("from_start_time", "to_start_time")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        """Reject naive datetimes so the window is unambiguous."""

        if value.tzinfo is None:
            raise ValueError("Datetimes must include a timezone, e.g. 2026-12-01T00:00:00Z.")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def require_bounded_window(self) -> "TimeWindow":
        """Keep the window ordered and at most 31 days long."""

        if self.to_start_time <= self.from_start_time:
            raise ValueError("to_start_time must be after from_start_time.")
        if self.to_start_time - self.from_start_time > MAX_WINDOW:
            raise ValueError("The time window can be at most 31 days.")
        return self


class PreviewRequest(TimeWindow):
    """Page through completed root observations."""

    limit: int = Field(default=20, ge=1, le=MAX_PREVIEW_LIMIT)
    cursor: str | None = Field(default=None, max_length=4096)


class PreviewItem(BaseModel):
    """A masked, truncated look at one root observation."""

    model_config = ConfigDict(extra="forbid")

    root_observation_id: str
    trace_id: str
    name: str | None
    type: str | None
    start_time: str | None
    end_time: str | None
    input_snippet: str | None
    output_snippet: str | None


class PreviewResponse(BaseModel):
    """One page of previews and the cursor for the next page."""

    model_config = ConfigDict(extra="forbid")

    items: list[PreviewItem]
    next_cursor: str | None


class ImportRequest(TimeWindow):
    """Root observations the developer chose to import."""

    root_observation_ids: list[str] = Field(min_length=1, max_length=MAX_IMPORT_ROOTS)

    @field_validator("root_observation_ids")
    @classmethod
    def require_unique_ids(cls, value: list[str]) -> list[str]:
        """Strip IDs and reject blanks and duplicates."""

        cleaned = [item.strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("Root observation IDs cannot be blank.")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Root observation IDs must be unique.")
        return cleaned


class ToolCall(BaseModel):
    """One instrumented TOOL observation under the selected root."""

    model_config = ConfigDict(extra="forbid")

    observation_id: str
    name: str | None
    input: str | None
    output: str | None
    level: str | None
    status_message: str | None
    start_time: str | None
    end_time: str | None
    latency_ms: float | None


class ImportedTrace(BaseModel):
    """An evaluation case rebuilt from one selected root's branch."""

    model_config = ConfigDict(extra="forbid")

    root_observation_id: str
    trace_id: str
    case: EvaluationCase
    application_telemetry: ApplicationTelemetry
    tool_calls: list[ToolCall]
    observation_count: int = Field(ge=0)
    warnings: list[str]


class ImportFailure(BaseModel):
    """A selected root that could not be imported, with a safe reason."""

    model_config = ConfigDict(extra="forbid")

    root_observation_id: str
    message: str


class ImportResponse(BaseModel):
    """Imported cases and isolated per-root failures."""

    model_config = ConfigDict(extra="forbid")

    imported: list[ImportedTrace]
    errors: list[ImportFailure]


class ToolSelectionStatus(str, Enum):
    """PASSED/FAILED only when a rubric exists; otherwise NOT_EVALUATED."""

    PASSED = "passed"
    FAILED = "failed"
    NOT_EVALUATED = "not_evaluated"


class ToolSelectionResult(BaseModel):
    """Outcome of the deterministic allowed-tools rule."""

    model_config = ConfigDict(extra="forbid")

    status: ToolSelectionStatus
    explanation: str
    observed_tools: list[str]
    unexpected_tools: list[str]


def _first_message(exc: ValueError) -> str:
    """Return a configuration message without echoing secret values."""

    errors = getattr(exc, "errors", None)
    if callable(errors):
        for error in errors():
            message = str(error.get("msg", "")).removeprefix("Value error, ")
            if message:
                return message
    return "The Langfuse configuration is invalid."
