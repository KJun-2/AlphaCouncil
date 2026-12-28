"""Audit DB, persistence, atomic file export, replay verification, and review gate storage."""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from .contracts import AgentState

SECRET_KEY_PARTS = (
    "key",
    "secret",
    "token",
    "password",
    "authorization",
    "user_agent",
    "contact",
)
REDACTED = "[REDACTED]"


class AuditError(RuntimeError):
    """Operational error raised by the audit and persistence layer."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


def _is_secret_key(key: Any) -> bool:
    normalized = str(key).lower().replace("-", "_")
    return any(part in normalized for part in SECRET_KEY_PARTS)


def _redact_value(value: Any) -> Any:
    if isinstance(value, dict):
        return redact_secrets(value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_value(item) for item in value]
    return value


def redact_secrets(data: dict[str, Any]) -> dict[str, Any]:
    """Recursively mask keys that may hold credentials or contact headers."""
    redacted: dict[str, Any] = {}
    for key, value in data.items():
        if _is_secret_key(key):
            redacted[key] = REDACTED
        else:
            redacted[key] = _redact_value(value)
    return redacted


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: Path | str) -> None:
    """Create audit tables idempotently (compatible with demo.py runs table)."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT,
                    ticker TEXT,
                    as_of TEXT,
                    profile TEXT,
                    status TEXT,
                    verdict TEXT,
                    elapsed_ms INTEGER,
                    renderer_version TEXT,
                    state_json TEXT,
                    report_md TEXT,
                    op_status TEXT,
                    error_code TEXT
                )
                """
            )
            existing_cols = {
                row[1] for row in db.execute("PRAGMA table_info(runs)").fetchall()
            }
            for col_name, col_type in (
                ("profile", "TEXT"),
                ("renderer_version", "TEXT"),
                ("op_status", "TEXT"),
                ("error_code", "TEXT"),
            ):
                if col_name not in existing_cols:
                    db.execute(f"ALTER TABLE runs ADD COLUMN {col_name} {col_type}")

            db.execute(
                """
                CREATE TABLE IF NOT EXISTS run_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    node TEXT NOT NULL,
                    role TEXT NOT NULL,
                    round INTEGER NOT NULL,
                    attempt INTEGER NOT NULL,
                    code TEXT NOT NULL,
                    model TEXT,
                    prompt_version TEXT,
                    latency_ms INTEGER,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    created_at TEXT NOT NULL,
                    UNIQUE(run_id, node, role, round, attempt)
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS run_inputs (
                    run_id TEXT PRIMARY KEY,
                    schema_version TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    calendar_version TEXT NOT NULL,
                    source_manifest_json TEXT NOT NULL,
                    snapshot_json TEXT
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS run_reviews (
                    run_id TEXT PRIMARY KEY,
                    decision TEXT NOT NULL CHECK (decision IN ('approve', 'reject')),
                    note TEXT NOT NULL,
                    decided_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_ticker_started ON runs(ticker, started_at DESC)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_run_events_run_id ON run_events(run_id, id)"
            )
    except sqlite3.Error as exc:
        raise AuditError("DB_ERROR", f"Failed to initialize audit DB: {exc}") from exc


def _atomic_write_text(target: Path, content: str) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except OSError:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


class AuditStore:
    """SQLite-backed audit log and atomic artifact exporter for AlphaCouncil runs."""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir)
        self.db_path = self.base_dir / "audit.db"
        init_db(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def save_run_inputs(
        self,
        run_id: str,
        *,
        schema_version: str,
        config: dict[str, Any],
        calendar_version: str,
        source_manifest: dict[str, Any] | list[Any],
        snapshot_json: str | None,
    ) -> None:
        """Persist redacted run configuration and input manifest idempotently."""
        safe_config = redact_secrets(config)
        config_json = json.dumps(safe_config, ensure_ascii=False, sort_keys=True)
        manifest_json = json.dumps(source_manifest, ensure_ascii=False, sort_keys=True)
        try:
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    INSERT OR IGNORE INTO run_inputs (
                        run_id, schema_version, config_json, calendar_version,
                        source_manifest_json, snapshot_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        schema_version,
                        config_json,
                        calendar_version,
                        manifest_json,
                        snapshot_json,
                    ),
                )
        except sqlite3.Error as exc:
            raise AuditError("DB_ERROR", f"Failed to save run inputs: {exc}") from exc

    def get_inputs(self, run_id: str) -> dict[str, Any] | None:
        """Return stored run_inputs row for run_id, or None if absent."""
        try:
            with closing(self._connect()) as db:
                row = db.execute(
                    "SELECT * FROM run_inputs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                return dict(row) if row is not None else None
        except sqlite3.Error as exc:
            raise AuditError("DB_ERROR", f"Failed to read run inputs: {exc}") from exc

    def append_events(self, run_id: str, events: list[dict[str, Any]]) -> int:
        """Append run_events rows, deduplicating by (run_id, node, role, round, attempt)."""
        if not events:
            return 0
        inserted = 0
        try:
            with closing(self._connect()) as db, db:
                for event in events:
                    cursor = db.execute(
                        """
                        INSERT OR IGNORE INTO run_events (
                            run_id, node, role, round, attempt, code,
                            model, prompt_version, latency_ms,
                            input_tokens, output_tokens, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            run_id,
                            str(event.get("node") or ""),
                            str(event.get("role") or ""),
                            int(event["round"]) if event.get("round") is not None else 0,
                            int(event["attempt"]) if event.get("attempt") is not None else 1,
                            str(event.get("code") or "OK"),
                            event.get("model"),
                            event.get("prompt_version"),
                            event.get("latency_ms"),
                            event.get("input_tokens"),
                            event.get("output_tokens"),
                            str(event.get("created_at") or _utc_now_iso()),
                        ),
                    )
                    inserted += cursor.rowcount
        except sqlite3.Error as exc:
            raise AuditError("DB_ERROR", f"Failed to append events: {exc}") from exc
        return inserted

    def commit_run(
        self,
        run_id: str,
        *,
        started_at: str,
        state: AgentState,
        report_md: str,
        profile: str,
        elapsed_ms: int,
        renderer_version: str = "1.0",
        pending_review: bool = False,
    ) -> Path:
        """Commit final state & report to SQLite first, then export files atomically."""
        op_status = "PENDING_REVIEW" if pending_review else "COMPLETED"
        state_json = state.model_dump_json()
        try:
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    INSERT INTO runs (
                        run_id, started_at, ticker, as_of, profile,
                        status, verdict, elapsed_ms, renderer_version,
                        state_json, report_md, op_status, error_code
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        started_at,
                        state.snapshot.ticker,
                        str(state.snapshot.as_of),
                        profile,
                        state.status,
                        state.risk.verdict,
                        elapsed_ms,
                        renderer_version,
                        state_json,
                        report_md,
                        op_status,
                        None,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise AuditError(
                "DUPLICATE_RUN", f"Run {run_id} has already been committed."
            ) from exc
        except sqlite3.Error as exc:
            raise AuditError("DB_ERROR", f"Failed to commit run {run_id}: {exc}") from exc

        return self.export_run_files(run_id)

    def export_run_files(self, run_id: str) -> Path:
        """Export committed report.md and state.json from DB atomically."""
        run = self.get_run(run_id)
        state_json = run.get("state_json")
        report_md = run.get("report_md")
        if state_json is None or report_md is None:
            raise AuditError(
                "EXPORT_FAILED",
                f"Run {run_id} has no committed state_json or report_md to export.",
            )

        pretty_state = (
            json.dumps(json.loads(state_json), ensure_ascii=False, indent=2) + "\n"
        )
        target_dir = self.base_dir / run_id
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(target_dir / "report.md", report_md)
            _atomic_write_text(target_dir / "state.json", pretty_state)
        except OSError as exc:
            raise AuditError(
                "EXPORT_FAILED", f"Failed to export files for run {run_id}: {exc}"
            ) from exc
        return target_dir

    def record_operational_failure(
        self,
        run_id: str,
        *,
        started_at: str,
        ticker: str,
        as_of: str,
        profile: str,
        error_code: str,
        elapsed_ms: int = 0,
    ) -> None:
        """Record an operational failure with op_status='FAILED' and error_code."""
        try:
            with closing(self._connect()) as db, db:
                db.execute(
                    """
                    INSERT INTO runs (
                        run_id, started_at, ticker, as_of, profile,
                        status, verdict, elapsed_ms, renderer_version,
                        state_json, report_md, op_status, error_code
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        started_at,
                        ticker,
                        as_of,
                        profile,
                        None,
                        None,
                        elapsed_ms,
                        None,
                        None,
                        None,
                        "FAILED",
                        error_code,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise AuditError(
                "DUPLICATE_RUN", f"Run {run_id} already exists in audit DB."
            ) from exc
        except sqlite3.Error as exc:
            raise AuditError(
                "DB_ERROR", f"Failed to record operational failure: {exc}"
            ) from exc

    def list_runs(
        self, *, ticker: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """List runs ordered by started_at descending, optionally filtered by ticker."""
        try:
            with closing(self._connect()) as db:
                if ticker is not None:
                    rows = db.execute(
                        """
                        SELECT run_id, started_at, ticker, as_of, profile, status,
                               verdict, elapsed_ms, renderer_version, op_status, error_code
                        FROM runs
                        WHERE ticker = ?
                        ORDER BY started_at DESC
                        LIMIT ?
                        """,
                        (ticker, limit),
                    ).fetchall()
                else:
                    rows = db.execute(
                        """
                        SELECT run_id, started_at, ticker, as_of, profile, status,
                               verdict, elapsed_ms, renderer_version, op_status, error_code
                        FROM runs
                        ORDER BY started_at DESC
                        LIMIT ?
                        """,
                        (limit,),
                    ).fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            raise AuditError("DB_ERROR", f"Failed to list runs: {exc}") from exc

    def get_run(self, run_id: str) -> dict[str, Any]:
        """Fetch a single run record or raise AuditError(NOT_FOUND)."""
        try:
            with closing(self._connect()) as db:
                row = db.execute(
                    "SELECT * FROM runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise AuditError("DB_ERROR", f"Failed to get run {run_id}: {exc}") from exc
        if row is None:
            raise AuditError("NOT_FOUND", f"Run {run_id} not found.")
        return dict(row)

    def get_events(self, run_id: str) -> list[dict[str, Any]]:
        """Return ordered audit events for run_id."""
        try:
            with closing(self._connect()) as db:
                rows = db.execute(
                    "SELECT * FROM run_events WHERE run_id = ? ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            raise AuditError(
                "DB_ERROR", f"Failed to read events for {run_id}: {exc}"
            ) from exc

    def verify_replay(
        self, run_id: str, render_fn: Callable[[AgentState], str]
    ) -> tuple[AgentState, str]:
        """Re-validate stored state and verify re-rendered markdown matches stored report_md."""
        run = self.get_run(run_id)
        state_json = run.get("state_json")
        stored_report = run.get("report_md")
        if state_json is None or stored_report is None:
            raise AuditError(
                "REPLAY_MISMATCH",
                f"Run {run_id} has no stored state_json or report_md to replay.",
            )
        state = AgentState.model_validate_json(state_json)
        rendered = render_fn(state)
        if rendered != stored_report:
            raise AuditError(
                "REPLAY_MISMATCH",
                f"Replayed report for run {run_id} does not match stored report.",
            )
        return state, rendered

    def record_review(
        self,
        run_id: str,
        *,
        decision: Literal["approve", "reject"],
        note: str = "",
    ) -> dict[str, Any]:
        """Record a single approve/reject review decision and mark run COMPLETED."""
        if decision not in ("approve", "reject"):
            raise ValueError(f"Unsupported review decision: {decision!r}")
        decided_at = _utc_now_iso()
        try:
            with closing(self._connect()) as db, db:
                exists = db.execute(
                    "SELECT 1 FROM runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if exists is None:
                    raise AuditError("NOT_FOUND", f"Run {run_id} not found.")

                try:
                    db.execute(
                        """
                        INSERT INTO run_reviews (run_id, decision, note, decided_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (run_id, decision, note, decided_at),
                    )
                except sqlite3.IntegrityError as exc:
                    raise AuditError(
                        "DUPLICATE_REVIEW",
                        f"Review decision already recorded for run {run_id}.",
                    ) from exc

                db.execute(
                    "UPDATE runs SET op_status = 'COMPLETED' WHERE run_id = ?",
                    (run_id,),
                )
        except AuditError:
            raise
        except sqlite3.Error as exc:
            raise AuditError(
                "DB_ERROR", f"Failed to record review for {run_id}: {exc}"
            ) from exc

        return {
            "run_id": run_id,
            "decision": decision,
            "note": note,
            "decided_at": decided_at,
        }

    def get_review(self, run_id: str) -> dict[str, Any] | None:
        """Fetch review decision for run_id, or None if not reviewed."""
        try:
            with closing(self._connect()) as db:
                row = db.execute(
                    "SELECT run_id, decision, note, decided_at FROM run_reviews WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                return dict(row) if row is not None else None
        except sqlite3.Error as exc:
            raise AuditError(
                "DB_ERROR", f"Failed to get review for {run_id}: {exc}"
            ) from exc
