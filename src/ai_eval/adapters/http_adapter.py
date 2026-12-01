"""Collect AI application outputs from one approved HTTP endpoint.

The public request never chooses the target URL. The operator sets
AI_EVAL_TARGET_URL, which keeps this connector from becoming an open proxy.
"""

import logging
import os
import time
from collections.abc import Sequence
from json import JSONDecodeError
from urllib.parse import urlsplit

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
)

from ai_eval.datasets.models import EvaluationCase
from ai_eval.runner.models import CaseEvaluation
from ai_eval.telemetry.models import ApplicationTelemetry
from ai_eval.telemetry.usage import usage_from_payload

logger = logging.getLogger(__name__)

MAX_HTTP_PROMPTS = 10
MAX_TIMEOUT_SECONDS = 600
DEFAULT_TIMEOUT_SECONDS = 20
DEFAULT_REQUEST_FIELD = "question"
DEFAULT_RESPONSE_FIELD = "answer"
_REQUEST_ID_HEADERS = ("x-request-id", "request-id")
_TIMEOUT_MESSAGE = "The AI application did not respond before the timeout."
_UNREACHABLE_MESSAGE = "The AI application could not be reached."
_UNSUCCESSFUL_MESSAGE = "The AI application returned an unsuccessful response."
_UNREADABLE_MESSAGE = (
    "The AI application returned a response that could not be read."
)
_MISSING_ANSWER_MESSAGE = (
    "The AI application response did not include the configured answer field."
)
_EMPTY_ANSWER_MESSAGE = (
    "The AI application response did not include a text answer."
)
_INVALID_ANSWER_MESSAGE = (
    "The AI application response could not be stored as an evaluation case."
)


class ConnectorConfigError(Exception):
    """Raised when the connector environment is missing or invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ConnectorRequestError(Exception):
    """Raised when one target request fails with a safe message."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class HttpConnectorSettings(BaseModel):
    """Operator configuration for the single approved target endpoint."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    target_url: str
    request_field: str = Field(
        default=DEFAULT_REQUEST_FIELD,
        min_length=1,
        max_length=100,
    )
    response_field: str = Field(
        default=DEFAULT_RESPONSE_FIELD,
        min_length=1,
        max_length=100,
    )
    bearer_token: SecretStr | None = None
    timeout_seconds: float = Field(
        default=DEFAULT_TIMEOUT_SECONDS,
        gt=0,
        le=MAX_TIMEOUT_SECONDS,
        allow_inf_nan=False,
    )
    access_key: SecretStr | None = None
    provider: str | None = None
    model_name: str | None = None

    @field_validator("target_url")
    @classmethod
    def require_http_url(cls, value: str) -> str:
        """Accept only an absolute http or https endpoint."""

        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                "AI_EVAL_TARGET_URL must be an absolute http or https URL."
            )
        return value

    @field_validator("provider", "model_name", mode="before")
    @classmethod
    def blank_identity_is_unset(cls, value: object) -> object:
        """Treat a blank provider or model as unidentified."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("bearer_token", "access_key", mode="before")
    @classmethod
    def blank_secret_is_unset(cls, value: object) -> object:
        """Treat a blank secret as unset rather than as a password."""

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @classmethod
    def from_env(cls) -> "HttpConnectorSettings":
        """Load the connector settings from the process environment."""

        target_url = os.environ.get("AI_EVAL_TARGET_URL", "").strip()
        if not target_url:
            raise ConnectorConfigError(
                "Set AI_EVAL_TARGET_URL to the approved AI application endpoint."
            )
        try:
            return cls(
                target_url=target_url,
                request_field=_env_text(
                    "AI_EVAL_REQUEST_FIELD",
                    DEFAULT_REQUEST_FIELD,
                ),
                response_field=_env_text(
                    "AI_EVAL_RESPONSE_FIELD",
                    DEFAULT_RESPONSE_FIELD,
                ),
                bearer_token=_env_optional("AI_EVAL_TARGET_BEARER_TOKEN"),
                timeout_seconds=_timeout_from_env(),
                access_key=_env_optional("AI_EVAL_ACCESS_KEY"),
                provider=_env_optional("AI_EVAL_TARGET_PROVIDER"),
                model_name=_env_optional("AI_EVAL_TARGET_MODEL"),
            )
        except ValidationError as exc:
            raise ConnectorConfigError(_config_message(exc)) from exc


class HttpPrompt(BaseModel):
    """One prompt to send to the approved AI application."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    input: str = Field(min_length=1)
    expected_output: str | None = None
    context: list[str] = Field(default_factory=list)
    expected_behavior: list[str] = Field(default_factory=list)

    @field_validator("expected_output")
    @classmethod
    def blank_expected_is_unknown(cls, value: str | None) -> str | None:
        """Store a missing expected answer as unknown."""

        if value is None or not value.strip():
            return None
        return value


class HttpCollectRequest(BaseModel):
    """A bounded batch of prompts. The target URL is not part of this body."""

    model_config = ConfigDict(extra="forbid")

    prompts: list[HttpPrompt] = Field(
        min_length=1,
        max_length=MAX_HTTP_PROMPTS,
    )


class CapturedApplicationOutput(BaseModel):
    """An application response and the telemetry for that request."""

    model_config = ConfigDict(extra="forbid")

    case: EvaluationCase
    application_telemetry: ApplicationTelemetry


class HttpCollectError(BaseModel):
    """One target request that did not produce an application output."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    input: str
    message: str = Field(min_length=1)


class HttpCollectResponse(BaseModel):
    """Captured outputs and isolated request failures."""

    model_config = ConfigDict(extra="forbid")

    captured: list[CapturedApplicationOutput]
    errors: list[HttpCollectError]


def collect_outputs(
    prompts: Sequence[HttpPrompt],
    settings: HttpConnectorSettings,
    client: httpx.Client,
) -> HttpCollectResponse:
    """Send prompts one at a time and isolate each failed request."""

    captured: list[CapturedApplicationOutput] = []
    errors: list[HttpCollectError] = []
    for index, prompt in enumerate(prompts):
        outcome = _collect_one(index, prompt, settings, client)
        if isinstance(outcome, CapturedApplicationOutput):
            captured.append(outcome)
            continue
        errors.append(outcome)
    return HttpCollectResponse(captured=captured, errors=errors)


def attach_application_telemetry(
    records: Sequence[CaseEvaluation],
    captured: Sequence[CapturedApplicationOutput],
) -> None:
    """Copy captured telemetry onto records produced for the same outputs."""

    if not _matches_captured(records, captured):
        return
    for record, item in zip(records, captured, strict=True):
        record.application_telemetry = item.application_telemetry


def _collect_one(
    index: int,
    prompt: HttpPrompt,
    settings: HttpConnectorSettings,
    client: httpx.Client,
) -> CapturedApplicationOutput | HttpCollectError:
    """Capture one output, or a safe error that is not a quality result."""

    try:
        return _request_output(prompt, settings, client)
    except ConnectorRequestError as exc:
        _log_failure(index, exc)
        return HttpCollectError(
            index=index,
            input=prompt.input,
            message=exc.message,
        )


def capture_response(
    prompt: HttpPrompt,
    settings: HttpConnectorSettings,
    response: httpx.Response,
    latency_ms: float,
) -> CapturedApplicationOutput:
    """Normalize one HTTP response into a case and application telemetry."""

    if not response.is_success:
        raise ConnectorRequestError(_UNSUCCESSFUL_MESSAGE)
    answer = _read_answer(response, settings.response_field)
    return CapturedApplicationOutput(
        case=_case_from(prompt, answer),
        application_telemetry=_telemetry(latency_ms, response, settings),
    )


def build_target_headers(
    settings: HttpConnectorSettings,
) -> dict[str, str]:
    """Build outbound headers without retaining them for logging."""

    return _headers(settings)


def log_connector_failure(index: int, exc: ConnectorRequestError) -> None:
    """Log a connector failure without its message or cause text."""

    _log_failure(index, exc)


def _request_output(
    prompt: HttpPrompt,
    settings: HttpConnectorSettings,
    client: httpx.Client,
) -> CapturedApplicationOutput:
    """Call the approved endpoint and normalize a successful answer."""

    started = time.perf_counter()
    response = _post_prompt(prompt, settings, client)
    latency_ms = (time.perf_counter() - started) * 1000
    return capture_response(prompt, settings, response, latency_ms)


def _post_prompt(
    prompt: HttpPrompt,
    settings: HttpConnectorSettings,
    client: httpx.Client,
) -> httpx.Response:
    """Post one prompt and translate transport failures into safe errors."""

    try:
        response = client.post(
            settings.target_url,
            json={settings.request_field: prompt.input},
            headers=_headers(settings),
            timeout=settings.timeout_seconds,
        )
    except httpx.TimeoutException as exc:
        raise ConnectorRequestError(_TIMEOUT_MESSAGE) from exc
    except httpx.TransportError as exc:
        raise ConnectorRequestError(_UNREACHABLE_MESSAGE) from exc
    if not response.is_success:
        raise ConnectorRequestError(_UNSUCCESSFUL_MESSAGE)
    return response


def _read_answer(response: httpx.Response, response_field: str) -> str:
    """Read the configured flat text field from a JSON object."""

    payload = _read_json(response)
    if not isinstance(payload, dict):
        raise ConnectorRequestError(_UNREADABLE_MESSAGE)
    if response_field not in payload:
        raise ConnectorRequestError(_MISSING_ANSWER_MESSAGE)
    answer = payload[response_field]
    if not isinstance(answer, str) or not answer.strip():
        raise ConnectorRequestError(_EMPTY_ANSWER_MESSAGE)
    return answer


def _read_json(response: httpx.Response) -> object:
    """Parse a JSON body without exposing its contents in an error."""

    try:
        return response.json()
    except (JSONDecodeError, UnicodeError, ValueError) as exc:
        raise ConnectorRequestError(_UNREADABLE_MESSAGE) from exc


def _case_from(prompt: HttpPrompt, answer: str) -> EvaluationCase:
    """Build an evaluation case from the prompt and the application answer."""

    try:
        return EvaluationCase(
            input=prompt.input,
            actual_output=answer,
            expected_output=prompt.expected_output,
            context=list(prompt.context),
            expected_behavior=list(prompt.expected_behavior),
        )
    except ValidationError as exc:
        raise ConnectorRequestError(_INVALID_ANSWER_MESSAGE) from exc


def _telemetry(
    latency_ms: float,
    response: httpx.Response,
    settings: HttpConnectorSettings,
) -> ApplicationTelemetry:
    """Record latency, token usage, and the provider/model identity."""

    payload = _payload_or_none(response)
    provider, model_name = _identity(payload, settings)
    return ApplicationTelemetry(
        source="http_api",
        provider=provider,
        model_name=model_name,
        latency_ms=latency_ms,
        usage=usage_from_payload(payload),
        request_id=_request_id(response),
    )


def _identity(
    payload: object,
    settings: HttpConnectorSettings,
) -> tuple[str | None, str | None]:
    """Prefer the configured provider, then the response's own model."""

    provider = settings.provider or _reported_text(payload, "provider")
    model_name = _reported_text(payload, "model") or settings.model_name
    return provider, model_name


def _reported_text(payload: object, field_name: str) -> str | None:
    """Return one non-empty text field from a JSON object."""

    if not isinstance(payload, dict):
        return None
    value = payload.get(field_name)
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _payload_or_none(response: httpx.Response) -> object | None:
    """Return a JSON body, or None when it cannot be read again."""

    try:
        return response.json()
    except (JSONDecodeError, UnicodeError, ValueError):
        return None


def _request_id(response: httpx.Response) -> str | None:
    """Return a request identifier supplied by the application, if any."""

    for name in _REQUEST_ID_HEADERS:
        value = response.headers.get(name)
        if value and value.strip():
            return value.strip()
    return None


def _headers(settings: HttpConnectorSettings) -> dict[str, str]:
    """Build outbound headers without retaining them for logging."""

    headers = {"Accept": "application/json"}
    if settings.bearer_token is None:
        return headers
    token = settings.bearer_token.get_secret_value()
    headers["Authorization"] = f"Bearer {token}"
    return headers


def _matches_captured(
    records: Sequence[CaseEvaluation],
    captured: Sequence[CapturedApplicationOutput],
) -> bool:
    """Return whether every record belongs to the captured output."""

    if len(records) != len(captured):
        return False
    return all(
        _same_output(record, item)
        for record, item in zip(records, captured, strict=True)
    )


def _same_output(
    record: CaseEvaluation,
    item: CapturedApplicationOutput,
) -> bool:
    """Return whether a record repeats one captured prompt and answer."""

    return (
        record.case.input == item.case.input
        and record.case.actual_output == item.case.actual_output
    )


def _env_text(name: str, default: str) -> str:
    """Return a configured text value, or the default when it is blank."""

    value = os.environ.get(name, "").strip()
    if not value:
        return default
    return value


def _env_optional(name: str) -> str | None:
    """Return a configured secret, or None when it is unset."""

    value = os.environ.get(name, "").strip()
    if not value:
        return None
    return value


def _timeout_from_env() -> float:
    """Parse the configured per-request timeout."""

    raw = os.environ.get("AI_EVAL_TARGET_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return float(DEFAULT_TIMEOUT_SECONDS)
    try:
        return float(raw)
    except ValueError as exc:
        raise ConnectorConfigError(
            "AI_EVAL_TARGET_TIMEOUT_SECONDS must be a positive number."
        ) from exc


def _config_message(exc: ValidationError) -> str:
    """Describe an invalid setting without repeating the supplied value."""

    location = exc.errors()[0].get("loc", ("configuration",))
    field = location[0] if location else "configuration"
    return f"Invalid connector configuration for {field}."


def _log_failure(index: int, exc: ConnectorRequestError) -> None:
    """Log the failure type without request headers or response bodies."""

    cause = exc.__cause__
    cause_name = type(cause).__name__ if cause is not None else "response"
    logger.warning(
        "HTTP connector request %s failed (%s).",
        index,
        cause_name,
    )
