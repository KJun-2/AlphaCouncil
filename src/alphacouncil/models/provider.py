"""Model provider protocol, single-layer retry loop, call budget, and independent analyst runner."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from ..contracts import AgentOpinion, MarketSnapshot
from ..roles import RoleRegistry, build_analyst_messages

T = TypeVar("T", bound=BaseModel)

# Error codes
ERR_AUTH_ERROR = "AUTH_ERROR"
ERR_NON_LOCAL_URL = "NON_LOCAL_URL"
ERR_TIMEOUT = "TIMEOUT"
ERR_CONNECTION_ERROR = "CONNECTION_ERROR"
ERR_TOOL_CALL_FORBIDDEN = "TOOL_CALL_FORBIDDEN"
ERR_HTTP_ERROR = "HTTP_ERROR"
ERR_EMPTY_RESPONSE = "EMPTY_RESPONSE"
ERR_VALIDATION_ERROR = "VALIDATION_ERROR"
ERR_BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"

NON_RETRYABLE_CODES = frozenset({
    ERR_AUTH_ERROR,
    ERR_NON_LOCAL_URL,
    ERR_TOOL_CALL_FORBIDDEN,
    ERR_BUDGET_EXHAUSTED,
})


class ModelError(RuntimeError):
    """Structured error raised by ModelProvider implementations and budget checks."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        retryable: bool,
        latency_ms: int = 0,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.latency_ms = latency_ms


@dataclass(frozen=True)
class ModelCallResult:
    content: str
    model: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class AttemptRecord:
    role: str
    round: int
    attempt: int
    code: str
    model: str
    prompt_version: str
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None


class ModelProvider(Protocol):
    def generate(
        self,
        *,
        role: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        model: str,
        timeout_s: int,
        max_tokens: int,
    ) -> ModelCallResult: ...


class CallBudget:
    """Tracks total model calls across a run against a strict ceiling."""

    def __init__(self, max_calls: int = 27) -> None:
        if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 0:
            raise ValueError("max_calls must be a non-negative integer")
        self.max_calls = max_calls
        self._used = 0

    @staticmethod
    def expected_max_calls(
        analyst_count: int,
        max_rounds: int,
        max_attempts: int = 3,
    ) -> int:
        if analyst_count < 1 or max_rounds < 1 or max_attempts < 1:
            raise ValueError("analyst_count, max_rounds, and max_attempts must be >= 1")
        return (analyst_count + 2 * max_rounds + 1) * max_attempts

    @classmethod
    def for_run(
        cls,
        analyst_count: int,
        max_rounds: int,
        max_attempts: int = 3,
    ) -> CallBudget:
        return cls(max_calls=cls.expected_max_calls(analyst_count, max_rounds, max_attempts))

    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return max(0, self.max_calls - self._used)

    def reserve(self) -> int:
        if self._used >= self.max_calls:
            raise ModelError(
                f"Call budget exhausted ({self._used}/{self.max_calls})",
                code=ERR_BUDGET_EXHAUSTED,
                retryable=False,
            )
        self._used += 1
        return self._used


def _validation_fields(exc: Exception) -> list[str]:
    """Extract only safe field path identifiers from validation errors (never raw input text)."""
    if isinstance(exc, ValidationError):
        fields: list[str] = []
        for err in exc.errors():
            loc = err.get("loc", ())
            field_path = ".".join(str(part) for part in loc) if loc else "root"
            if field_path not in fields:
                fields.append(field_path)
        return fields or ["root"]

    msg = str(exc)
    lower = msg.lower()
    if "역할" in msg or "role" in lower:
        return ["role"]
    if "근거" in msg or "evidence" in lower:
        return ["evidence_ids"]
    if "반박" in msg or "reply_to" in lower:
        return ["reply_to"]
    return ["root"]


def _build_retry_feedback(code: str, fields: list[str]) -> dict[str, str]:
    field_list = ", ".join(fields) if fields else "root"
    return {
        "role": "user",
        "content": (
            f"Validation failed (code={code}, fields={field_list}). "
            "Return only a valid JSON object matching the required schema."
        ),
    }


def invoke_structured(
    provider: ModelProvider,
    *,
    role: str,
    messages: list[dict[str, str]],
    response_model: type[T],
    model: str,
    prompt_version: str,
    timeout_s: int = 120,
    max_tokens: int = 800,
    round_num: int = 0,
    max_attempts: int = 3,
    budget: CallBudget | None = None,
    extra_validator: Callable[[T], None] | None = None,
) -> tuple[T | None, str | None, list[AttemptRecord]]:
    """Invoke a ModelProvider with single-layer retry (initial + up to 2 retries).

    Aborts immediately on non-retryable errors (AUTH_ERROR, NON_LOCAL_URL,
    TOOL_CALL_FORBIDDEN, BUDGET_EXHAUSTED). On parse or validation errors,
    retries with concise feedback containing only the error code and failing fields.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    schema = response_model.model_json_schema()
    base_messages = [dict(m) for m in messages]
    records: list[AttemptRecord] = []
    retry_feedback: dict[str, str] | None = None
    last_code = ERR_VALIDATION_ERROR

    for attempt in range(1, max_attempts + 1):
        if budget is not None:
            try:
                budget.reserve()
            except ModelError as err:
                records.append(
                    AttemptRecord(
                        role=role,
                        round=round_num,
                        attempt=attempt,
                        code=err.code,
                        model=model,
                        prompt_version=prompt_version,
                        latency_ms=0,
                        input_tokens=None,
                        output_tokens=None,
                    )
                )
                return None, err.code, records

        attempt_messages = list(base_messages)
        if retry_feedback is not None:
            attempt_messages.append(retry_feedback)

        try:
            result = provider.generate(
                role=role,
                messages=attempt_messages,
                schema=schema,
                model=model,
                timeout_s=timeout_s,
                max_tokens=max_tokens,
            )
        except ModelError as err:
            last_code = err.code
            records.append(
                AttemptRecord(
                    role=role,
                    round=round_num,
                    attempt=attempt,
                    code=err.code,
                    model=model,
                    prompt_version=prompt_version,
                    latency_ms=err.latency_ms,
                    input_tokens=None,
                    output_tokens=None,
                )
            )
            if not err.retryable or err.code in NON_RETRYABLE_CODES:
                return None, err.code, records
            retry_feedback = _build_retry_feedback(err.code, ["root"])
            continue

        if not result.content or not result.content.strip():
            last_code = ERR_EMPTY_RESPONSE
            records.append(
                AttemptRecord(
                    role=role,
                    round=round_num,
                    attempt=attempt,
                    code=ERR_EMPTY_RESPONSE,
                    model=result.model,
                    prompt_version=prompt_version,
                    latency_ms=result.latency_ms,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                )
            )
            retry_feedback = _build_retry_feedback(ERR_EMPTY_RESPONSE, ["root"])
            continue

        try:
            parsed = response_model.model_validate_json(result.content)
            if extra_validator is not None:
                extra_validator(parsed)
        except (ValidationError, ValueError) as exc:
            last_code = ERR_VALIDATION_ERROR
            fields = _validation_fields(exc)
            records.append(
                AttemptRecord(
                    role=role,
                    round=round_num,
                    attempt=attempt,
                    code=ERR_VALIDATION_ERROR,
                    model=result.model,
                    prompt_version=prompt_version,
                    latency_ms=result.latency_ms,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                )
            )
            retry_feedback = _build_retry_feedback(ERR_VALIDATION_ERROR, fields)
            continue

        records.append(
            AttemptRecord(
                role=role,
                round=round_num,
                attempt=attempt,
                code="OK",
                model=result.model,
                prompt_version=prompt_version,
                latency_ms=result.latency_ms,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
            )
        )
        return parsed, None, records

    return None, last_code, records


def run_independent_analysts(
    provider: ModelProvider,
    snapshot: MarketSnapshot,
    registry: RoleRegistry,
    *,
    default_model: str,
    timeout_s: int = 120,
    max_attempts: int = 3,
    budget: CallBudget | None = None,
) -> tuple[dict[str, AgentOpinion], dict[str, str], list[AttemptRecord]]:
    """Run all enabled analyst roles independently against deep-copied snapshots.

    Returns (opinions, failures, attempt_records) in deterministic role order.
    Explicit abstentions (NEUTRAL, 0.0, [], []) are moved to failures.
    """
    analyst_roles = registry.active_analysts()
    active_budget = (
        budget
        if budget is not None
        else CallBudget.for_run(len(analyst_roles), max_rounds=2, max_attempts=max_attempts)
    )

    opinions: dict[str, AgentOpinion] = {}
    failures: dict[str, str] = {}
    all_records: list[AttemptRecord] = []

    for role_spec in analyst_roles:
        isolated_snapshot = snapshot.model_copy(deep=True)
        messages = build_analyst_messages(role_spec, isolated_snapshot)
        model_name = role_spec.model or default_model

        def _validate(
            opinion: AgentOpinion,
            _snap: MarketSnapshot = isolated_snapshot,
            _role_id: str = role_spec.id,
        ) -> None:
            opinion.check(_snap, _role_id)

        parsed, failure_reason, records = invoke_structured(
            provider,
            role=role_spec.id,
            messages=messages,
            response_model=AgentOpinion,
            model=model_name,
            prompt_version=role_spec.prompt_version,
            timeout_s=timeout_s,
            max_tokens=role_spec.max_tokens,
            round_num=0,
            max_attempts=max_attempts,
            budget=active_budget,
            extra_validator=_validate,
        )
        all_records.extend(records)

        if parsed is None:
            failures[role_spec.id] = failure_reason or ERR_VALIDATION_ERROR
        elif not parsed.key_points:
            failures[role_spec.id] = "ABSTAINED"
        else:
            opinions[role_spec.id] = parsed

    return opinions, failures, all_records
