"""AlphaCouncil MVP CLI and testable service functions."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal

for _trace_var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
    os.environ[_trace_var] = "false"

from langgraph.checkpoint.sqlite import SqliteSaver

from .audit import AuditError, AuditStore
from .contracts import AgentState, MarketSnapshot
from .models.ollama import OllamaModelProvider
from .models.provider import ModelProvider
from .pipeline import build_mvp_graph
from .providers.news import AlpacaNewsClient
from .providers.prices import AlpacaPriceClient
from .providers.sec import SecClient
from .report import RENDERER_VERSION, SECTIONS, render_report, scrub_secrets
from .roles import RoleConfigError, load_roles
from .session import Session, SessionError, TradingCalendar, default_us_calendar, resolve_session
from .snapshot import assemble_market_snapshot

TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.-]{0,9}$")
DEFAULT_PROFILE = "us-local"
SUPPORTED_PROFILES = ("us-local",)
DEFAULT_RUNS_DIR = Path("runs")
DEFAULT_MODEL_FALLBACK = "qwen2.5:14b"
_SECRET_ENV_VARS = (
    "APCA_API_KEY_ID",
    "APCA_API_SECRET_KEY",
    "SEC_USER_AGENT",
    "OPENAI_API_KEY",
)

SnapshotLoader = Callable[[str, Session], MarketSnapshot]


class CLIInputError(ValueError):
    """Raised when CLI arguments or pre-execution configuration are invalid."""

    def __init__(self, message: str, *, code: str = "INVALID_INPUT") -> None:
        super().__init__(message)
        self.code = code


class CLIOperationalError(RuntimeError):
    """Raised when an operational or storage failure occurs after run initialization."""

    def __init__(self, message: str, *, run_id: str, code: str = "OPERATIONAL_ERROR") -> None:
        super().__init__(message)
        self.run_id = run_id
        self.code = code


@dataclass(frozen=True)
class AnalyzeResult:
    """Structured result returned by execute_analyze."""

    run_id: str
    ticker: str
    as_of: str
    session_date: str
    feed: str
    status: str
    verdict: str | None
    op_status: str
    report_path: Path
    state: AgentState


@dataclass(frozen=True)
class ResumeResult:
    """Structured result returned by execute_resume."""

    run_id: str
    mode: Literal["export_only", "checkpoint_resume"]
    ticker: str
    as_of: str
    session_date: str
    feed: str
    status: str
    verdict: str | None
    op_status: str
    report_path: Path
    state: AgentState


def _default_model() -> str:
    value = os.environ.get("ALPHACOUNCIL_MODEL", "").strip()
    return value or DEFAULT_MODEL_FALLBACK


def _sanitize_error_text(text: str) -> str:
    """Scrub secret patterns and any live collector secret env values from error output."""
    cleaned = scrub_secrets(text)
    for var_name in _SECRET_ENV_VARS:
        secret_val = os.environ.get(var_name)
        if secret_val and len(secret_val) >= 4:
            cleaned = cleaned.replace(secret_val, "[REDACTED]")
    return cleaned


def validate_ticker(ticker: str) -> str:
    """Validate US equity ticker format against ^[A-Z][A-Z0-9.-]{0,9}$."""
    if not isinstance(ticker, str) or not TICKER_RE.fullmatch(ticker):
        raise CLIInputError(
            f"Invalid ticker {ticker!r}: must match {TICKER_RE.pattern}",
            code="INVALID_TICKER",
        )
    return ticker


def parse_as_of(as_of: str | date) -> date:
    """Parse an ISO YYYY-MM-DD date string or pass through a date instance."""
    if isinstance(as_of, date) and not isinstance(as_of, datetime):
        return as_of
    if not isinstance(as_of, str):
        raise CLIInputError(f"Invalid --as-of date: {as_of!r}", code="INVALID_DATE")
    try:
        return date.fromisoformat(as_of.strip())
    except ValueError as exc:
        raise CLIInputError(
            f"Invalid --as-of date {as_of!r}: expected YYYY-MM-DD",
            code="INVALID_DATE",
        ) from exc


def default_snapshot_loader(
    ticker: str,
    session: Session,
    *,
    calendar: TradingCalendar,
    now_utc: datetime | None = None,
) -> MarketSnapshot:
    """Collect live US prices, SEC fundamentals, and news into a verified MarketSnapshot."""
    apca_key = os.environ.get("APCA_API_KEY_ID", "").strip()
    apca_secret = os.environ.get("APCA_API_SECRET_KEY", "").strip()
    sec_user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
    missing_env = [
        name
        for name, val in (
            ("APCA_API_KEY_ID", apca_key),
            ("APCA_API_SECRET_KEY", apca_secret),
            ("SEC_USER_AGENT", sec_user_agent),
        )
        if not val
    ]
    if missing_env:
        raise CLIInputError(
            f"Missing required collector environment variables: {', '.join(missing_env)}",
            code="MISSING_CREDENTIALS",
        )

    feed = os.environ.get("ALPHACOUNCIL_ALPACA_FEED", "iex").strip().lower()
    allow_sip = feed == "sip" and os.environ.get("ALPHACOUNCIL_ALLOW_SIP", "").lower() == "true"
    collected_at = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)

    price_client = AlpacaPriceClient(
        api_key=apca_key,
        api_secret=apca_secret,
        feed="sip" if allow_sip else "iex",
        allow_sip=allow_sip,
    )
    prices = price_client.fetch_price_series(
        ticker=ticker,
        session=session,
        calendar=calendar,
        collected_at=collected_at,
    )

    sec_client = SecClient(user_agent=sec_user_agent)
    fundamentals = sec_client.fetch_annual_fundamentals(
        ticker=ticker,
        session=session,
        collected_at=collected_at,
    )

    news_client = AlpacaNewsClient(api_key=apca_key, api_secret=apca_secret)
    news = news_client.fetch_news(
        ticker=ticker,
        session=session,
        collected_at=collected_at,
    )

    return assemble_market_snapshot(
        ticker=ticker,
        session=session,
        prices=prices,
        fundamentals=fundamentals,
        news=news,
    )


def execute_analyze(
    ticker: str,
    *,
    as_of: str | date,
    profile: str = DEFAULT_PROFILE,
    rounds: int = 2,
    review_gate: bool = False,
    runs_dir: Path | str = DEFAULT_RUNS_DIR,
    roles_file: Path | str | None = None,
    model: str | None = None,
    run_id: str | None = None,
    snapshot_loader: SnapshotLoader | None = None,
    model_provider: ModelProvider | None = None,
    calendar: TradingCalendar | None = None,
    now_utc: datetime | None = None,
    timeout_s: int = 120,
    max_attempts: int = 3,
    max_calls: int | None = None,
) -> AnalyzeResult:
    """Validate inputs, persist run_inputs, execute the MVP graph, commit, and export files."""
    valid_ticker = validate_ticker(ticker)
    as_of_date = parse_as_of(as_of)

    if profile not in SUPPORTED_PROFILES:
        raise CLIInputError(
            f"Unsupported profile {profile!r}: expected one of {', '.join(SUPPORTED_PROFILES)}",
            code="INVALID_PROFILE",
        )
    if rounds not in (1, 2):
        raise CLIInputError(
            f"Invalid rounds {rounds!r}: must be 1 or 2",
            code="INVALID_ROUNDS",
        )

    active_calendar = calendar or default_us_calendar()
    active_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    session = resolve_session(as_of_date, active_now, active_calendar)
    roles = load_roles(roles_file)

    if snapshot_loader is not None:
        snapshot = snapshot_loader(valid_ticker, session)
    else:
        snapshot = default_snapshot_loader(
            valid_ticker,
            session,
            calendar=active_calendar,
            now_utc=active_now,
        )

    active_run_id = run_id or uuid.uuid4().hex
    runs_path = Path(runs_dir)
    runs_path.mkdir(parents=True, exist_ok=True)
    store = AuditStore(runs_path)

    started_at = active_now.isoformat()
    resolved_model = model or _default_model()

    run_config: dict[str, Any] = {
        "profile": profile,
        "rounds": rounds,
        "review_gate": review_gate,
        "default_model": resolved_model,
        "roles_file": str(roles_file) if roles_file is not None else "roles.toml",
        "timeout_s": timeout_s,
        "max_attempts": max_attempts,
        "max_calls": max_calls,
        "roles": {
            spec.id: {
                "kind": spec.kind,
                "enabled": spec.enabled,
                "max_tokens": spec.max_tokens,
                "model": spec.model or resolved_model,
                "prompt_version": spec.prompt_version,
            }
            for spec in roles.roles.values()
        },
    }
    source_manifest = {
        sid: src.model_dump(mode="json") for sid, src in snapshot.sources.items()
    }

    # Persist run_inputs BEFORE running any models.
    store.save_run_inputs(
        active_run_id,
        schema_version=snapshot.schema_version,
        config=run_config,
        calendar_version=session.calendar_version,
        source_manifest=source_manifest,
        snapshot_json=snapshot.model_dump_json(),
    )

    provider = model_provider or OllamaModelProvider()
    checkpoint_db = runs_path / "checkpoints.db"
    graph_config = {"configurable": {"thread_id": active_run_id}, "max_concurrency": 1}
    start_perf = time.perf_counter()

    try:
        with SqliteSaver.from_conn_string(str(checkpoint_db)) as saver:
            graph = build_mvp_graph(
                provider,
                roles,
                resolved_model,
                timeout_s=timeout_s,
                max_attempts=max_attempts,
                max_calls=max_calls,
                checkpointer=saver,
            )
            result = graph.invoke(
                {
                    "run_id": active_run_id,
                    "max_rounds": rounds,
                    "snapshot": snapshot.model_dump_json(),
                },
                config=graph_config,
            )

        events = list(result.get("events", []))
        if events:
            store.append_events(active_run_id, events)

        state = AgentState.model_validate_json(result["terminal"])
        report_md = render_report(state, renderer_version=RENDERER_VERSION)
        elapsed_ms = round((time.perf_counter() - start_perf) * 1000)

        target_dir = store.commit_run(
            active_run_id,
            started_at=started_at,
            state=state,
            report_md=report_md,
            profile=profile,
            elapsed_ms=elapsed_ms,
            renderer_version=RENDERER_VERSION,
            pending_review=review_gate,
        )
    except AuditError as exc:
        if exc.code != "EXPORT_FAILED":
            _maybe_record_failure(
                store,
                checkpoint_db=checkpoint_db,
                run_id=active_run_id,
                started_at=started_at,
                ticker=valid_ticker,
                as_of=as_of_date.isoformat(),
                profile=profile,
                error_code=exc.code,
                elapsed_ms=round((time.perf_counter() - start_perf) * 1000),
            )
        raise CLIOperationalError(
            _sanitize_error_text(str(exc)),
            run_id=active_run_id,
            code=exc.code,
        ) from exc
    except Exception as exc:
        _preserve_partial_events(store, checkpoint_db, active_run_id)
        _maybe_record_failure(
            store,
            checkpoint_db=checkpoint_db,
            run_id=active_run_id,
            started_at=started_at,
            ticker=valid_ticker,
            as_of=as_of_date.isoformat(),
            profile=profile,
            error_code=type(exc).__name__,
            elapsed_ms=round((time.perf_counter() - start_perf) * 1000),
        )
        raise CLIOperationalError(
            _sanitize_error_text(str(exc)),
            run_id=active_run_id,
            code=type(exc).__name__,
        ) from exc

    op_status = "PENDING_REVIEW" if review_gate else "COMPLETED"
    return AnalyzeResult(
        run_id=active_run_id,
        ticker=state.snapshot.ticker,
        as_of=str(state.snapshot.as_of),
        session_date=str(state.snapshot.session_date),
        feed=state.snapshot.feed,
        status=state.status,
        verdict=state.risk.verdict,
        op_status=op_status,
        report_path=target_dir / "report.md",
        state=state,
    )


def _has_checkpoint(checkpoint_db: Path, run_id: str) -> bool:
    if not checkpoint_db.is_file():
        return False
    try:
        with SqliteSaver.from_conn_string(str(checkpoint_db)) as saver:
            return saver.get_tuple({"configurable": {"thread_id": run_id}}) is not None
    except Exception:
        return False


def _preserve_partial_events(store: AuditStore, checkpoint_db: Path, run_id: str) -> None:
    if not checkpoint_db.is_file():
        return
    try:
        with SqliteSaver.from_conn_string(str(checkpoint_db)) as saver:
            tup = saver.get_tuple({"configurable": {"thread_id": run_id}})
            if tup is None:
                return
            channel_values = tup.checkpoint.get("channel_values", {})
            events = channel_values.get("events")
            if isinstance(events, list) and events:
                store.append_events(run_id, events)
    except Exception:
        pass


def _maybe_record_failure(
    store: AuditStore,
    *,
    checkpoint_db: Path,
    run_id: str,
    started_at: str,
    ticker: str,
    as_of: str,
    profile: str,
    error_code: str,
    elapsed_ms: int,
) -> None:
    """Record operational failure in audit.db unless a resumable checkpoint or committed row exists."""
    if _has_checkpoint(checkpoint_db, run_id):
        return
    try:
        store.get_run(run_id)
        return
    except AuditError as exc:
        if exc.code != "NOT_FOUND":
            return
    try:
        store.record_operational_failure(
            run_id,
            started_at=started_at,
            ticker=ticker,
            as_of=as_of,
            profile=profile,
            error_code=error_code,
            elapsed_ms=elapsed_ms,
        )
    except AuditError:
        pass


def execute_history(
    *,
    ticker: str | None = None,
    limit: int = 50,
    runs_dir: Path | str = DEFAULT_RUNS_DIR,
) -> list[dict[str, Any]]:
    """List runs from AuditStore without calling models or market providers."""
    valid_ticker = validate_ticker(ticker) if ticker is not None else None
    if isinstance(limit, bool) or limit < 1:
        raise CLIInputError("limit must be a positive integer", code="INVALID_ARGUMENT")
    store = AuditStore(runs_dir)
    return store.list_runs(ticker=valid_ticker, limit=limit)


def execute_show(
    run_id: str,
    *,
    section: str | None = None,
    runs_dir: Path | str = DEFAULT_RUNS_DIR,
) -> str:
    """Read a committed run from AuditStore and return full stored report or a rendered section."""
    if section is not None and section not in SECTIONS:
        raise CLIInputError(
            f"Unsupported section {section!r}: expected one of {', '.join(SECTIONS)}",
            code="INVALID_SECTION",
        )
    store = AuditStore(runs_dir)
    run = store.get_run(run_id)
    state_json = run.get("state_json")
    report_md = run.get("report_md")
    if state_json is None or report_md is None:
        raise AuditError(
            "NOT_COMMITTED",
            f"Run {run_id} has no committed report to display.",
        )
    if section is None:
        return str(report_md)
    state = AgentState.model_validate_json(state_json)
    renderer_version = str(run.get("renderer_version") or RENDERER_VERSION)
    return render_report(state, renderer_version=renderer_version, section=section)


def execute_replay(
    run_id: str,
    *,
    verify: bool = False,
    runs_dir: Path | str = DEFAULT_RUNS_DIR,
) -> tuple[AgentState, str]:
    """Re-render a stored run from state_json and optionally verify byte-for-byte match."""
    store = AuditStore(runs_dir)
    run = store.get_run(run_id)
    renderer_version = str(run.get("renderer_version") or RENDERER_VERSION)
    if verify:
        return store.verify_replay(
            run_id,
            lambda st: render_report(st, renderer_version=renderer_version),
        )
    state_json = run.get("state_json")
    if state_json is None:
        raise AuditError(
            "REPLAY_MISMATCH",
            f"Run {run_id} has no stored state_json to replay.",
        )
    state = AgentState.model_validate_json(state_json)
    return state, render_report(state, renderer_version=renderer_version)


def execute_resume(
    run_id: str,
    *,
    runs_dir: Path | str = DEFAULT_RUNS_DIR,
    roles_file: Path | str | None = None,
    model: str | None = None,
    model_provider: ModelProvider | None = None,
    timeout_s: int | None = None,
    max_attempts: int | None = None,
    max_calls: int | None = None,
) -> ResumeResult:
    """Resume an interrupted run: re-export committed DB state or continue from checkpoint."""
    runs_path = Path(runs_dir)
    store = AuditStore(runs_path)

    existing_run: dict[str, Any] | None = None
    try:
        existing_run = store.get_run(run_id)
    except AuditError as exc:
        if exc.code != "NOT_FOUND":
            raise

    # Case 1: Already committed in audit.db -> re-export files only (0 model calls, no duplicate commit).
    if (
        existing_run is not None
        and existing_run.get("state_json") is not None
        and existing_run.get("report_md") is not None
    ):
        try:
            target_dir = store.export_run_files(run_id)
        except AuditError as exc:
            raise CLIOperationalError(
                _sanitize_error_text(str(exc)),
                run_id=run_id,
                code=exc.code,
            ) from exc
        state = AgentState.model_validate_json(existing_run["state_json"])
        return ResumeResult(
            run_id=run_id,
            mode="export_only",
            ticker=state.snapshot.ticker,
            as_of=str(state.snapshot.as_of),
            session_date=str(state.snapshot.session_date),
            feed=state.snapshot.feed,
            status=state.status,
            verdict=state.risk.verdict,
            op_status=str(existing_run.get("op_status") or "COMPLETED"),
            report_path=target_dir / "report.md",
            state=state,
        )

    if existing_run is not None:
        raise AuditError(
            "UNRECOVERABLE_RUN",
            f"Run {run_id} ended with operational failure ({existing_run.get('error_code')}) and cannot be resumed.",
        )

    # Case 2: Interrupted mid-graph in checkpoints.db (not yet committed in audit.db).
    checkpoint_db = runs_path / "checkpoints.db"
    if not checkpoint_db.is_file():
        raise AuditError(
            "NOT_FOUND",
            f"No committed run or checkpoint database found for {run_id}.",
        )

    inputs = store.get_inputs(run_id)
    saved_cfg: dict[str, Any] = {}
    if inputs is not None and inputs.get("config_json"):
        try:
            saved_cfg = json.loads(inputs["config_json"])
        except json.JSONDecodeError:
            saved_cfg = {}

    profile = str(saved_cfg.get("profile") or DEFAULT_PROFILE)
    review_gate = bool(saved_cfg.get("review_gate", False))
    resolved_model = model or str(saved_cfg.get("default_model") or _default_model())
    resolved_timeout = timeout_s if timeout_s is not None else int(saved_cfg.get("timeout_s", 120))
    resolved_max_attempts = (
        max_attempts if max_attempts is not None else int(saved_cfg.get("max_attempts", 3))
    )
    resolved_max_calls = max_calls if max_calls is not None else saved_cfg.get("max_calls")

    roles = load_roles(roles_file)
    provider = model_provider or OllamaModelProvider()
    graph_config = {"configurable": {"thread_id": run_id}, "max_concurrency": 1}
    start_perf = time.perf_counter()

    try:
        with SqliteSaver.from_conn_string(str(checkpoint_db)) as saver:
            graph = build_mvp_graph(
                provider,
                roles,
                resolved_model,
                timeout_s=resolved_timeout,
                max_attempts=resolved_max_attempts,
                max_calls=resolved_max_calls,
                checkpointer=saver,
            )
            snapshot_state = graph.get_state(graph_config)
            if not snapshot_state.values:
                raise AuditError(
                    "NOT_FOUND",
                    f"No checkpoint found for run {run_id}.",
                )

            if snapshot_state.next:
                result = graph.invoke(None, config=graph_config)
            else:
                result = dict(snapshot_state.values)

        if "terminal" not in result:
            raise AuditError(
                "CHECKPOINT_INCOMPLETE",
                f"Resumed run {run_id} did not produce a terminal state.",
            )

        events = list(result.get("events", []))
        if events:
            store.append_events(run_id, events)

        state = AgentState.model_validate_json(result["terminal"])
        report_md = render_report(state, renderer_version=RENDERER_VERSION)
        elapsed_ms = round((time.perf_counter() - start_perf) * 1000)
        started_at = datetime.now(timezone.utc).isoformat()

        target_dir = store.commit_run(
            run_id,
            started_at=started_at,
            state=state,
            report_md=report_md,
            profile=profile,
            elapsed_ms=elapsed_ms,
            renderer_version=RENDERER_VERSION,
            pending_review=review_gate,
        )
    except AuditError as exc:
        if exc.code == "NOT_FOUND":
            raise
        raise CLIOperationalError(
            _sanitize_error_text(str(exc)),
            run_id=run_id,
            code=exc.code,
        ) from exc
    except Exception as exc:
        _preserve_partial_events(store, checkpoint_db, run_id)
        raise CLIOperationalError(
            _sanitize_error_text(str(exc)),
            run_id=run_id,
            code=type(exc).__name__,
        ) from exc

    op_status = "PENDING_REVIEW" if review_gate else "COMPLETED"
    return ResumeResult(
        run_id=run_id,
        mode="checkpoint_resume",
        ticker=state.snapshot.ticker,
        as_of=str(state.snapshot.as_of),
        session_date=str(state.snapshot.session_date),
        feed=state.snapshot.feed,
        status=state.status,
        verdict=state.risk.verdict,
        op_status=op_status,
        report_path=target_dir / "report.md",
        state=state,
    )


def execute_review(
    run_id: str,
    *,
    decision: Literal["approve", "reject"],
    note: str = "",
    runs_dir: Path | str = DEFAULT_RUNS_DIR,
) -> dict[str, Any]:
    """Record a single approve/reject review decision with zero external actions."""
    if decision not in ("approve", "reject"):
        raise CLIInputError(
            f"Unsupported review decision {decision!r}: expected 'approve' or 'reject'",
            code="INVALID_DECISION",
        )
    store = AuditStore(runs_dir)
    return store.record_review(run_id, decision=decision, note=note)


def _format_run_summary(result: AnalyzeResult | ResumeResult) -> str:
    lines = [
        f"run_id: {result.run_id}",
        f"session_date: {result.session_date}",
        f"feed: {result.feed}",
        f"status: {result.status}",
        f"verdict: {result.verdict or 'NO_VERDICT'}",
        f"report: {result.report_path}",
    ]
    if result.op_status == "PENDING_REVIEW":
        lines.append(f"review: PENDING_REVIEW (run `alphacouncil review {result.run_id} --decision approve|reject`)")
    return "\n".join(lines)


def _format_history_rows(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No runs found."
    lines: list[str] = []
    for row in rows:
        status_display = row.get("status") or row.get("op_status") or "UNKNOWN"
        verdict_display = row.get("verdict") or "NO_VERDICT"
        lines.append(
            f"{row['run_id']} | {row.get('started_at', '')} | {row.get('ticker', '')} | "
            f"{row.get('as_of', '')} | {status_display} | {verdict_display}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argparse parser for all 6 MVP subcommands."""
    parser = argparse.ArgumentParser(
        prog="alphacouncil",
        description="AlphaCouncil · Evidence-linked US equity research CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. analyze
    p_analyze = subparsers.add_parser("analyze", help="Run evidence-linked analysis for a US ticker")
    p_analyze.add_argument("ticker", help="US equity ticker (e.g. NVDA)")
    p_analyze.add_argument("--as-of", required=True, help="Point-in-time request date (YYYY-MM-DD)")
    p_analyze.add_argument("--profile", default=DEFAULT_PROFILE, help="Execution profile (default: us-local)")
    p_analyze.add_argument("--rounds", type=int, default=2, help="Debate rounds (1 or 2, default: 2)")
    p_analyze.add_argument("--review-gate", action="store_true", help="Mark run as PENDING_REVIEW after commit")
    p_analyze.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory for audit/checkpoints/reports")
    p_analyze.add_argument("--roles-file", default=None, help="Path to roles.toml (default: roles.toml)")

    # 2. history
    p_history = subparsers.add_parser("history", help="List past analysis runs")
    p_history.add_argument("--ticker", default=None, help="Filter by US equity ticker")
    p_history.add_argument("--limit", type=int, default=50, help="Maximum number of runs to list (default: 50)")
    p_history.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory containing audit.db")

    # 3. show
    p_show = subparsers.add_parser("show", help="Display a stored report or specific section")
    p_show.add_argument("run_id", help="Run ID to inspect")
    p_show.add_argument("--section", choices=SECTIONS, default=None, help="Optional report section to render")
    p_show.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory containing audit.db")

    # 4. replay
    p_replay = subparsers.add_parser("replay", help="Re-render a stored run from state_json")
    p_replay.add_argument("run_id", help="Run ID to replay")
    p_replay.add_argument("--verify", action="store_true", help="Verify re-rendered report matches stored report_md")
    p_replay.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory containing audit.db")

    # 5. resume
    p_resume = subparsers.add_parser("resume", help="Resume an interrupted run or retry failed file export")
    p_resume.add_argument("run_id", help="Run ID to resume")
    p_resume.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory containing audit.db & checkpoints.db")
    p_resume.add_argument("--roles-file", default=None, help="Path to roles.toml (default: roles.toml)")

    # 6. review
    p_review = subparsers.add_parser("review", help="Record an approve/reject review decision")
    p_review.add_argument("run_id", help="Run ID to review")
    p_review.add_argument("--decision", required=True, choices=("approve", "reject"), help="Review decision")
    p_review.add_argument("--note", default="", help="Optional review note")
    p_review.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory containing audit.db")

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    snapshot_loader: SnapshotLoader | None = None,
    model_provider: ModelProvider | None = None,
    calendar: TradingCalendar | None = None,
    now_utc: datetime | None = None,
) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "analyze":
            result = execute_analyze(
                args.ticker,
                as_of=args.as_of,
                profile=args.profile,
                rounds=args.rounds,
                review_gate=args.review_gate,
                runs_dir=args.runs_dir,
                roles_file=args.roles_file,
                snapshot_loader=snapshot_loader,
                model_provider=model_provider,
                calendar=calendar,
                now_utc=now_utc,
            )
            print(_format_run_summary(result))
            return 0

        if args.command == "history":
            rows = execute_history(
                ticker=args.ticker,
                limit=args.limit,
                runs_dir=args.runs_dir,
            )
            print(_format_history_rows(rows))
            return 0

        if args.command == "show":
            output = execute_show(
                args.run_id,
                section=args.section,
                runs_dir=args.runs_dir,
            )
            print(output, end="")
            return 0

        if args.command == "replay":
            _, rendered = execute_replay(
                args.run_id,
                verify=args.verify,
                runs_dir=args.runs_dir,
            )
            print(rendered, end="")
            return 0

        if args.command == "resume":
            result = execute_resume(
                args.run_id,
                runs_dir=args.runs_dir,
                roles_file=args.roles_file,
                model_provider=model_provider,
            )
            print(_format_run_summary(result))
            return 0

        if args.command == "review":
            record = execute_review(
                args.run_id,
                decision=args.decision,
                note=args.note,
                runs_dir=args.runs_dir,
            )
            print(
                f"run_id: {record['run_id']}\n"
                f"decision: {record['decision']}\n"
                f"decided_at: {record['decided_at']}"
            )
            return 0

        print(f"ERROR [UNKNOWN_COMMAND]: Unsupported command {args.command!r}", file=sys.stderr)
        return 2

    except (CLIInputError, SessionError, RoleConfigError) as exc:
        code = getattr(exc, "code", "INVALID_INPUT")
        print(f"ERROR [{code}]: {_sanitize_error_text(str(exc))}", file=sys.stderr)
        return 2
    except CLIOperationalError as exc:
        print(
            f"ERROR [{exc.code}]: {_sanitize_error_text(str(exc))}\n"
            f"run_id: {exc.run_id}\n"
            f"recovery: alphacouncil resume {exc.run_id}",
            file=sys.stderr,
        )
        return 1
    except AuditError as exc:
        print(f"ERROR [{exc.code}]: {_sanitize_error_text(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
