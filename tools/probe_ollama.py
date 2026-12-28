"""AC-02: Local Ollama model suitability probe for AlphaCouncil wire contracts.

Validates that a local OpenAI-compatible Ollama endpoint can produce schema-compliant,
evidence-linked JSON for the three core AlphaCouncil contracts:
- analyst -> AgentOpinion
- debate  -> DebateTurn
- risk    -> RiskAssessment

Strictly enforces loopback-only endpoints (127.0.0.1, localhost, ::1) and never
falls back to external or cloud endpoints.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.alphacouncil.contracts import (  # noqa: E402
    ROLES,
    AgentOpinion,
    DebateTurn,
    MarketSnapshot,
    RiskAssessment,
)
from src.alphacouncil.fixture import (  # noqa: E402
    debate_fixture,
    opinion_json,
    snapshot_fixture,
)

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_TIMEOUT = 120.0
ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
PROMPTS_DIR = REPO_ROOT / "prompts"

# Error codes
ERR_NON_LOCAL_URL = "NON_LOCAL_URL"
ERR_MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
ERR_TIMEOUT = "TIMEOUT"
ERR_CONNECTION_ERROR = "CONNECTION_ERROR"
ERR_SCHEMA_UNSUPPORTED = "SCHEMA_UNSUPPORTED"
ERR_VALIDATION_ERROR = "VALIDATION_ERROR"
ERR_HTTP_ERROR = "HTTP_ERROR"


@dataclass(frozen=True)
class ProbeSpec:
    kind: str
    model_cls: type[BaseModel]
    schema_name: str
    max_tokens: int
    prompt_file: str


PROBE_SPECS: dict[str, ProbeSpec] = {
    "analyst": ProbeSpec(
        kind="analyst",
        model_cls=AgentOpinion,
        schema_name="AgentOpinion",
        max_tokens=800,
        prompt_file="fundamental.md",
    ),
    "debate": ProbeSpec(
        kind="debate",
        model_cls=DebateTurn,
        schema_name="DebateTurn",
        max_tokens=800,
        prompt_file="bull.md",
    ),
    "risk": ProbeSpec(
        kind="risk",
        model_cls=RiskAssessment,
        schema_name="RiskAssessment",
        max_tokens=1200,
        prompt_file="risk.md",
    ),
}
PROBE_KINDS: tuple[str, ...] = ("analyst", "debate", "risk")


@dataclass(frozen=True)
class ProbeResult:
    kind: str
    ok: bool
    error_code: str | None
    error_detail: str | None
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True)
class ProbeReport:
    model: str
    base_url: str
    total: int
    passed: int
    failure_rate: float
    results: list[ProbeResult]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_local_base_url(base_url: str) -> str:
    """Validate that base_url targets a loopback host only and return normalized URL."""
    raw = (base_url or "").strip()
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in {"http", "https"} or host not in ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-local base URL {base_url!r}: only loopback hosts "
            f"({', '.join(sorted(ALLOWED_LOOPBACK_HOSTS))}) over http/https are allowed."
        )
    return raw.rstrip("/")


def is_local_base_url(base_url: str) -> bool:
    try:
        validate_local_base_url(base_url)
    except ValueError:
        return False
    return True


def _read_prompt(filename: str) -> str:
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()


def build_messages(kind: str, snapshot: MarketSnapshot) -> list[dict[str, str]]:
    """Build realistic system + user messages for the requested probe kind."""
    if kind not in PROBE_SPECS:
        raise ValueError(f"Unknown probe kind: {kind!r}")
    spec = PROBE_SPECS[kind]
    system_prompt = f"{_read_prompt('common.md')}\n\n{_read_prompt(spec.prompt_file)}"
    snapshot_json = snapshot.model_dump_json(indent=2)

    if kind == "analyst":
        user_prompt = (
            "다음 MarketSnapshot만 근거로 role='fundamental' 분석 의견을 JSON으로 출력하세요.\n\n"
            f"MarketSnapshot:\n{snapshot_json}"
        )
    elif kind == "debate":
        skeptic_reply = opinion_json("skeptic", snapshot, "ok")
        user_prompt = (
            "다음 MarketSnapshot과 skeptic 의견을 검토하여 side='bull', round=1, "
            "reply_to='skeptic' 토론 발언을 JSON으로 출력하세요.\n\n"
            f"MarketSnapshot:\n{snapshot_json}\n\n"
            f"skeptic 의견:\n{skeptic_reply}"
        )
    else:  # risk
        opinions = {role: json.loads(opinion_json(role, snapshot, "ok")) for role in ROLES}
        debate_turns = [
            {"side": side, "round": rnd, "reply_to": reply_to, "argument": arg}
            for side, rnd, reply_to, arg in debate_fixture()
        ]
        user_prompt = (
            "다음 MarketSnapshot, 분석가 의견, 토론 기록을 종합해 RiskAssessment를 JSON으로 출력하세요.\n\n"
            f"MarketSnapshot:\n{snapshot_json}\n\n"
            f"분석가 의견:\n{json.dumps(opinions, ensure_ascii=False, indent=2)}\n\n"
            f"토론 기록:\n{json.dumps(debate_turns, ensure_ascii=False, indent=2)}"
        )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def validate_payload(kind: str, raw_content: str, snapshot: MarketSnapshot) -> BaseModel:
    """Validate raw JSON text against the Pydantic contract and snapshot evidence IDs."""
    if kind == "analyst":
        opinion = AgentOpinion.model_validate_json(raw_content)
        opinion.check(snapshot, "fundamental")
        return opinion
    if kind == "debate":
        turn = DebateTurn.model_validate_json(raw_content)
        snapshot.check_ids(turn.argument.evidence_ids)
        return turn
    if kind == "risk":
        risk = RiskAssessment.model_validate_json(raw_content)
        if risk.verdict is not None or risk.rationale.evidence_ids:
            snapshot.check_ids(risk.rationale.evidence_ids)
        for scenario in risk.scenarios:
            snapshot.check_ids(scenario.evidence_ids)
        return risk
    raise ValueError(f"Unknown probe kind: {kind!r}")


def _extract_error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text.strip() or f"HTTP {response.status_code}"
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("code")
            if msg:
                return str(msg)
        elif isinstance(err, str) and err.strip():
            return err.strip()
        msg = body.get("message") or body.get("detail")
        if msg:
            return str(msg)
    return response.text.strip() or f"HTTP {response.status_code}"


def _classify_http_error(response: httpx.Response) -> tuple[str, str]:
    detail = _extract_error_message(response)
    lowered = detail.lower()
    if response.status_code == 404 or ("model" in lowered and "not found" in lowered):
        return ERR_MODEL_NOT_FOUND, detail
    if response.status_code in (400, 422) and any(
        token in lowered for token in ("response_format", "json_schema", "structured", "schema")
    ):
        return ERR_SCHEMA_UNSUPPORTED, detail
    return ERR_HTTP_ERROR, f"HTTP {response.status_code}: {detail}"


def _extract_tokens(body: dict[str, Any]) -> tuple[int | None, int | None]:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return None, None
    raw_in = usage.get("prompt_tokens", usage.get("input_tokens"))
    raw_out = usage.get("completion_tokens", usage.get("output_tokens"))
    in_tok = raw_in if isinstance(raw_in, int) and not isinstance(raw_in, bool) else None
    out_tok = raw_out if isinstance(raw_out, int) and not isinstance(raw_out, bool) else None
    return in_tok, out_tok


def _extract_content(body: dict[str, Any]) -> str | None:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    return content


def probe_one(
    kind: str,
    *,
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout_s: float = DEFAULT_TIMEOUT,
    snapshot: MarketSnapshot | None = None,
    client: httpx.Client | None = None,
) -> ProbeResult:
    """Run a single schema probe against a local OpenAI-compatible Ollama endpoint."""
    if kind not in PROBE_SPECS:
        raise ValueError(f"Unknown probe kind: {kind!r}")

    try:
        normalized_url = validate_local_base_url(base_url)
    except ValueError as exc:
        return ProbeResult(
            kind=kind,
            ok=False,
            error_code=ERR_NON_LOCAL_URL,
            error_detail=str(exc),
            latency_ms=0.0,
            input_tokens=None,
            output_tokens=None,
        )

    spec = PROBE_SPECS[kind]
    snap = snapshot if snapshot is not None else snapshot_fixture("ok")
    messages = build_messages(kind, snap)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": spec.max_tokens,
        "temperature": 0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": spec.schema_name,
                "strict": True,
                "schema": spec.model_cls.model_json_schema(),
            },
        },
    }
    url = f"{normalized_url}/chat/completions"

    own_client: httpx.Client | None = None
    active_client = client
    if active_client is None:
        own_client = httpx.Client(timeout=timeout_s)
        active_client = own_client

    start = time.perf_counter()
    try:
        response = active_client.post(url, json=payload, timeout=timeout_s)
    except httpx.TimeoutException as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return ProbeResult(
            kind=kind,
            ok=False,
            error_code=ERR_TIMEOUT,
            error_detail=str(exc) or f"Request timed out after {timeout_s}s",
            latency_ms=latency_ms,
            input_tokens=None,
            output_tokens=None,
        )
    except httpx.RequestError as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return ProbeResult(
            kind=kind,
            ok=False,
            error_code=ERR_CONNECTION_ERROR,
            error_detail=str(exc) or type(exc).__name__,
            latency_ms=latency_ms,
            input_tokens=None,
            output_tokens=None,
        )
    finally:
        if own_client is not None:
            own_client.close()

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    if response.status_code >= 400:
        code, detail = _classify_http_error(response)
        return ProbeResult(
            kind=kind,
            ok=False,
            error_code=code,
            error_detail=detail,
            latency_ms=latency_ms,
            input_tokens=None,
            output_tokens=None,
        )

    try:
        body = response.json()
    except ValueError as exc:
        return ProbeResult(
            kind=kind,
            ok=False,
            error_code=ERR_SCHEMA_UNSUPPORTED,
            error_detail=f"Response body is not valid JSON: {exc}",
            latency_ms=latency_ms,
            input_tokens=None,
            output_tokens=None,
        )

    if not isinstance(body, dict):
        return ProbeResult(
            kind=kind,
            ok=False,
            error_code=ERR_SCHEMA_UNSUPPORTED,
            error_detail="Response body is not a JSON object.",
            latency_ms=latency_ms,
            input_tokens=None,
            output_tokens=None,
        )

    input_tokens, output_tokens = _extract_tokens(body)
    content = _extract_content(body)
    if content is None:
        return ProbeResult(
            kind=kind,
            ok=False,
            error_code=ERR_SCHEMA_UNSUPPORTED,
            error_detail="Missing or empty choices[0].message.content.",
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    try:
        validate_payload(kind, content, snap)
    except (ValidationError, ValueError, json.JSONDecodeError) as exc:
        return ProbeResult(
            kind=kind,
            ok=False,
            error_code=ERR_VALIDATION_ERROR,
            error_detail=str(exc),
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    return ProbeResult(
        kind=kind,
        ok=True,
        error_code=None,
        error_detail=None,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def run_probes(
    *,
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout_s: float = DEFAULT_TIMEOUT,
    client: httpx.Client | None = None,
    kinds: Sequence[str] = PROBE_KINDS,
) -> ProbeReport:
    """Run all requested schema probes and return an aggregated ProbeReport."""
    snap = snapshot_fixture("ok")
    results: list[ProbeResult] = []

    if client is None and is_local_base_url(base_url):
        with httpx.Client(timeout=timeout_s) as own_client:
            for kind in kinds:
                results.append(
                    probe_one(
                        kind,
                        model=model,
                        base_url=base_url,
                        timeout_s=timeout_s,
                        snapshot=snap,
                        client=own_client,
                    )
                )
    else:
        for kind in kinds:
            results.append(
                probe_one(
                    kind,
                    model=model,
                    base_url=base_url,
                    timeout_s=timeout_s,
                    snapshot=snap,
                    client=client,
                )
            )

    total = len(results)
    passed = sum(1 for item in results if item.ok)
    failure_rate = round((total - passed) / total, 4) if total else 0.0
    return ProbeReport(
        model=model,
        base_url=base_url,
        total=total,
        passed=passed,
        failure_rate=failure_rate,
        results=results,
    )


def format_summary(report: ProbeReport) -> str:
    lines = [
        f"Ollama Probe | model={report.model} | base_url={report.base_url}",
        f"Result: {report.passed}/{report.total} passed (failure_rate={report.failure_rate:.2%})",
    ]
    for res in report.results:
        status = "PASS" if res.ok else f"FAIL [{res.error_code}]"
        tokens = f"in={res.input_tokens} out={res.output_tokens}"
        line = f"  - {res.kind:<8} {status} ({res.latency_ms:.1f} ms, {tokens})"
        if res.error_detail:
            first_line = res.error_detail.splitlines()[0][:140]
            line = f"{line} :: {first_line}"
        lines.append(line)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe a local Ollama model against AlphaCouncil's 3 Pydantic contracts."
    )
    parser.add_argument("--model", required=True, help="Local Ollama model name (e.g. qwen2.5:7b)")
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Local OpenAI-compatible base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"Per-request timeout in seconds (default: {int(DEFAULT_TIMEOUT)})",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional file path to write the full JSON ProbeReport",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = run_probes(
        model=args.model,
        base_url=args.base_url,
        timeout_s=args.timeout,
    )
    print(format_summary(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0 if report.total > 0 and report.passed == report.total else 1


if __name__ == "__main__":
    raise SystemExit(main())
