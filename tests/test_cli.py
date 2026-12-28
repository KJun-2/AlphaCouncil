"""Offline unit tests for AC-08: AlphaCouncil CLI integration layer."""
from __future__ import annotations

import io
import json
import os
import sqlite3
import tempfile
import unittest
from collections import defaultdict
from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

from src.alphacouncil import cli
from src.alphacouncil.audit import AuditError, AuditStore
from src.alphacouncil.contracts import Fact, MarketSnapshot, NewsItem, Source
from src.alphacouncil.fixture import debate_fixture, opinion_json, risk_fixture, snapshot_fixture
from src.alphacouncil.models.provider import ModelCallResult
from src.alphacouncil.session import Session, default_us_calendar


def _make_us_snapshot(ticker: str, session: Session, *, feed: str = "iex") -> MarketSnapshot:
    """Build a valid MarketSnapshot for a live-style US ticker/session using fixture values."""
    base = snapshot_fixture("ok")
    avail = session.cutoff
    sources = {
        sid: Source(
            provider=src.provider,
            ref=src.ref,
            available_at=avail,
            collected_at=avail,
        )
        for sid, src in base.sources.items()
    }
    facts = {
        key: Fact(
            value=fact.value,
            unit=fact.unit,
            period=fact.period,
            source_ids=list(fact.source_ids),
            formula=fact.formula,
            missing_reason=fact.missing_reason,
        )
        for key, fact in base.facts.items()
    }
    news = [
        NewsItem(
            id=item.id,
            headline=item.headline,
            summary=item.summary,
            source_id=item.source_id,
        )
        for item in base.news
    ]
    return MarketSnapshot(
        schema_version="1.0",
        ticker=ticker,
        as_of=session.as_of,
        session_date=session.session_date,
        cutoff=session.cutoff,
        feed=feed,
        sources=sources,
        facts=facts,
        news_status=base.news_status,
        news=news,
    )


class FakeModelProvider:
    """Deterministic offline ModelProvider for CLI tests."""

    def __init__(
        self,
        snapshot: MarketSnapshot,
        *,
        fail_on_role: str | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.fail_on_role = fail_on_role
        self.calls: list[dict[str, Any]] = []
        self._role_counts: dict[str, int] = defaultdict(int)
        self._debate_turns = {
            (side, rnd): {"side": side, "round": rnd, "reply_to": target, "argument": arg}
            for side, rnd, target, arg in debate_fixture()
        }

    def generate(
        self,
        *,
        role: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        model: str,
        timeout_s: int,
        max_tokens: int,
    ) -> ModelCallResult:
        self._role_counts[role] += 1
        self.calls.append({"role": role, "model": model, "max_tokens": max_tokens})

        if self.fail_on_role == role:
            raise RuntimeError(f"Simulated crash in role {role}")

        if role in ("fundamental", "technical", "value", "skeptic"):
            content = opinion_json(role, snapshot_fixture("ok"), "ok")
        elif role in ("bull", "bear"):
            user_text = messages[1]["content"]
            rnd = 1 if "Round: 1" in user_text else 2
            content = json.dumps(self._debate_turns[(role, rnd)], ensure_ascii=False)
        elif role == "risk":
            content = json.dumps(risk_fixture(), ensure_ascii=False)
        else:
            raise AssertionError(f"Unexpected role: {role}")

        return ModelCallResult(
            content=content,
            model=model,
            latency_ms=7,
            input_tokens=110,
            output_tokens=55,
        )


def _run_cli(
    argv: list[str],
    *,
    snapshot_loader=None,
    model_provider=None,
    calendar=None,
    now_utc=None,
) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        code = cli.main(
            argv,
            snapshot_loader=snapshot_loader,
            model_provider=model_provider,
            calendar=calendar,
            now_utc=now_utc,
        )
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


def _parse_kv_output(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in text.strip().splitlines():
        if ": " in line:
            key, value = line.split(": ", 1)
            parsed[key.strip()] = value.strip()
    return parsed


class CLITests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.runs_dir = Path(self._tmp.name) / "runs"
        self.calendar = default_us_calendar()
        # 2026-11-27 is Black Friday (early close 13:00 ET = 18:00:00Z).
        self.after_close_utc = datetime(2026, 11, 27, 18, 30, 0, tzinfo=timezone.utc)
        self.before_close_utc = datetime(2026, 11, 27, 17, 59, 59, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_langsmith_tracing_disabled_on_import(self) -> None:
        for var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
            self.assertEqual(os.environ.get(var), "false")

    def test_analyze_happy_path_creates_artifacts_and_hides_secrets(self) -> None:
        snapshots_built: list[MarketSnapshot] = []
        provider_holder: dict[str, FakeModelProvider] = {}

        def loader(ticker: str, session: Session) -> MarketSnapshot:
            snap = _make_us_snapshot(ticker, session)
            snapshots_built.append(snap)
            return snap

        # Build provider using the same snapshot shape
        session = cli.resolve_session(date(2026, 11, 27), self.after_close_utc, self.calendar)
        provider = FakeModelProvider(_make_us_snapshot("NVDA", session))
        provider_holder["p"] = provider

        secret_env = {
            "APCA_API_KEY_ID": "PKTESTSECRETKEY1234567890",
            "APCA_API_SECRET_KEY": "SUPER_SECRET_ALPACA_VALUE_9999",
            "SEC_USER_AGENT": "AlphaCouncilTest ops-secret@example.com",
        }
        with patch.dict(os.environ, secret_env, clear=False):
            code, out, err = _run_cli(
                [
                    "analyze",
                    "NVDA",
                    "--as-of",
                    "2026-11-27",
                    "--profile",
                    "us-local",
                    "--rounds",
                    "2",
                    "--review-gate",
                    "--runs-dir",
                    str(self.runs_dir),
                ],
                snapshot_loader=loader,
                model_provider=provider,
                calendar=self.calendar,
                now_utc=self.after_close_utc,
            )

        self.assertEqual(code, 0, msg=err)
        self.assertEqual(err, "")
        summary = _parse_kv_output(out)
        run_id = summary["run_id"]
        self.assertTrue(run_id)
        self.assertEqual(summary["session_date"], "2026-11-27")
        self.assertEqual(summary["feed"], "iex")
        self.assertEqual(summary["status"], "COMPLETED")
        self.assertEqual(summary["verdict"], "HOLD")
        self.assertIn("PENDING_REVIEW", summary["review"])

        # Verify files created
        self.assertTrue((self.runs_dir / "audit.db").is_file())
        self.assertTrue((self.runs_dir / "checkpoints.db").is_file())
        report_path = self.runs_dir / run_id / "report.md"
        state_path = self.runs_dir / run_id / "state.json"
        self.assertEqual(Path(summary["report"]), report_path)
        self.assertTrue(report_path.is_file())
        self.assertTrue(state_path.is_file())

        # Verify audit DB tables populated
        store = AuditStore(self.runs_dir)
        run_row = store.get_run(run_id)
        self.assertEqual(run_row["op_status"], "PENDING_REVIEW")
        self.assertEqual(run_row["ticker"], "NVDA")
        inputs_row = store.get_inputs(run_id)
        self.assertIsNotNone(inputs_row)
        self.assertEqual(inputs_row["calendar_version"], self.calendar.version)
        self.assertEqual(len(store.get_events(run_id)), 9)  # 4 analysts + 4 debate + 1 risk
        self.assertEqual(len(provider.calls), 9)

        # Verify zero secret leakage in stdout/stderr/report/db
        combined_text = out + err + report_path.read_text(encoding="utf-8") + inputs_row["config_json"]
        for secret_val in secret_env.values():
            self.assertNotIn(secret_val, combined_text)

    def test_analyze_future_date_open_session_and_invalid_ticker_make_zero_calls(self) -> None:
        loader_calls = 0

        def counting_loader(ticker: str, session: Session) -> MarketSnapshot:
            nonlocal loader_calls
            loader_calls += 1
            return _make_us_snapshot(ticker, session)

        session = cli.resolve_session(date(2026, 11, 27), self.after_close_utc, self.calendar)
        provider = FakeModelProvider(_make_us_snapshot("NVDA", session))

        # 1. Future date
        code, out, err = _run_cli(
            ["analyze", "NVDA", "--as-of", "2026-11-28", "--runs-dir", str(self.runs_dir)],
            snapshot_loader=counting_loader,
            model_provider=provider,
            calendar=self.calendar,
            now_utc=self.after_close_utc,
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("FUTURE_DATE", err)

        # 2. Open session (17:59:59Z on early-close day 18:00:00Z)
        code, out, err = _run_cli(
            ["analyze", "NVDA", "--as-of", "2026-11-27", "--runs-dir", str(self.runs_dir)],
            snapshot_loader=counting_loader,
            model_provider=provider,
            calendar=self.calendar,
            now_utc=self.before_close_utc,
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("SESSION_OPEN", err)

        # 3. Invalid ticker
        code, out, err = _run_cli(
            ["analyze", "123BAD", "--as-of", "2026-11-27", "--runs-dir", str(self.runs_dir)],
            snapshot_loader=counting_loader,
            model_provider=provider,
            calendar=self.calendar,
            now_utc=self.after_close_utc,
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("INVALID_TICKER", err)

        self.assertEqual(loader_calls, 0)
        self.assertEqual(len(provider.calls), 0)

    def test_history_and_show_work_with_zero_model_calls(self) -> None:
        session = cli.resolve_session(date(2026, 11, 27), self.after_close_utc, self.calendar)

        # Seed two runs: NVDA and AAPL
        nvda_snap = _make_us_snapshot("NVDA", session)
        aapl_snap = _make_us_snapshot("AAPL", session)
        nvda_res = cli.execute_analyze(
            "NVDA",
            as_of="2026-11-27",
            runs_dir=self.runs_dir,
            snapshot_loader=lambda t, s: nvda_snap,
            model_provider=FakeModelProvider(nvda_snap),
            calendar=self.calendar,
            now_utc=self.after_close_utc,
        )
        aapl_res = cli.execute_analyze(
            "AAPL",
            as_of="2026-11-27",
            runs_dir=self.runs_dir,
            snapshot_loader=lambda t, s: aapl_snap,
            model_provider=FakeModelProvider(aapl_snap),
            calendar=self.calendar,
            now_utc=self.after_close_utc,
        )

        # Neither history nor show should instantiate OllamaModelProvider or touch network
        with patch.object(cli, "OllamaModelProvider", side_effect=AssertionError("model called")):
            code, out, err = _run_cli(
                ["history", "--ticker", "NVDA", "--runs-dir", str(self.runs_dir)]
            )
            self.assertEqual(code, 0, msg=err)
            self.assertIn(nvda_res.run_id, out)
            self.assertNotIn(aapl_res.run_id, out)

            code, out, err = _run_cli(
                ["show", nvda_res.run_id, "--section", "debate", "--runs-dir", str(self.runs_dir)]
            )
            self.assertEqual(code, 0, msg=err)
            self.assertIn("## 반론과 재반박", out)
            self.assertNotIn("## 근거 대장", out)

            code, full_out, err = _run_cli(
                ["show", nvda_res.run_id, "--runs-dir", str(self.runs_dir)]
            )
            self.assertEqual(code, 0, msg=err)
            self.assertEqual(full_out, nvda_res.report_path.read_text(encoding="utf-8"))

    def test_replay_verify_succeeds_and_detects_tampered_report_md(self) -> None:
        session = cli.resolve_session(date(2026, 11, 27), self.after_close_utc, self.calendar)
        snap = _make_us_snapshot("NVDA", session)
        res = cli.execute_analyze(
            "NVDA",
            as_of="2026-11-27",
            runs_dir=self.runs_dir,
            snapshot_loader=lambda t, s: snap,
            model_provider=FakeModelProvider(snap),
            calendar=self.calendar,
            now_utc=self.after_close_utc,
        )

        code, out, err = _run_cli(
            ["replay", res.run_id, "--verify", "--runs-dir", str(self.runs_dir)]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertEqual(out, res.report_path.read_text(encoding="utf-8"))

        # Tamper report_md in audit.db
        with closing(sqlite3.connect(self.runs_dir / "audit.db")) as db, db:
            db.execute(
                "UPDATE runs SET report_md = report_md || '\nTAMPERED\n' WHERE run_id = ?",
                (res.run_id,),
            )

        code, out, err = _run_cli(
            ["replay", res.run_id, "--verify", "--runs-dir", str(self.runs_dir)]
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("REPLAY_MISMATCH", err)

    def test_resume_after_export_failure_reexports_with_zero_model_calls_and_no_duplicate_commit(self) -> None:
        session = cli.resolve_session(date(2026, 11, 27), self.after_close_utc, self.calendar)
        snap = _make_us_snapshot("NVDA", session)
        analyze_provider = FakeModelProvider(snap)

        # Simulate disk write failure inside export_run_files AFTER DB commit succeeds
        with patch.object(
            AuditStore,
            "export_run_files",
            side_effect=AuditError("EXPORT_FAILED", "Simulated disk full"),
        ):
            code, out, err = _run_cli(
                ["analyze", "NVDA", "--as-of", "2026-11-27", "--runs-dir", str(self.runs_dir)],
                snapshot_loader=lambda t, s: snap,
                model_provider=analyze_provider,
                calendar=self.calendar,
                now_utc=self.after_close_utc,
            )

        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")  # Never prints success!
        self.assertIn("EXPORT_FAILED", err)
        self.assertIn("alphacouncil resume ", err)

        # Extract run_id from stderr recovery line
        err_kv = _parse_kv_output(err)
        run_id = err_kv["run_id"]
        self.assertFalse((self.runs_dir / run_id / "report.md").exists())

        # Resume must re-export from DB with 0 model calls and no duplicate DB commit
        resume_provider = FakeModelProvider(snap)
        code, out, err = _run_cli(
            ["resume", run_id, "--runs-dir", str(self.runs_dir)],
            model_provider=resume_provider,
        )
        self.assertEqual(code, 0, msg=err)
        self.assertEqual(len(resume_provider.calls), 0)
        self.assertTrue((self.runs_dir / run_id / "report.md").is_file())
        self.assertTrue((self.runs_dir / run_id / "state.json").is_file())

        # Verify still exactly 1 row in runs table
        with closing(sqlite3.connect(self.runs_dir / "audit.db")) as db:
            count = db.execute("SELECT COUNT(*) FROM runs WHERE run_id = ?", (run_id,)).fetchone()[0]
        self.assertEqual(count, 1)

    def test_resume_mid_graph_checkpoint_continues_without_rerunning_completed_nodes(self) -> None:
        session = cli.resolve_session(date(2026, 11, 27), self.after_close_utc, self.calendar)
        snap = _make_us_snapshot("NVDA", session)
        crashing_provider = FakeModelProvider(snap, fail_on_role="risk")

        # First run crashes inside risk node (after analyze + 2 debate rounds are checkpointed)
        code, out, err = _run_cli(
            ["analyze", "NVDA", "--as-of", "2026-11-27", "--runs-dir", str(self.runs_dir)],
            snapshot_loader=lambda t, s: snap,
            model_provider=crashing_provider,
            calendar=self.calendar,
            now_utc=self.after_close_utc,
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("alphacouncil resume ", err)
        run_id = _parse_kv_output(err)["run_id"]

        # Not yet committed in runs table
        store = AuditStore(self.runs_dir)
        with self.assertRaises(AuditError) as ctx:
            store.get_run(run_id)
        self.assertEqual(ctx.exception.code, "NOT_FOUND")

        # Resume with healthy provider: should only call risk (1 call), not analyze/bull/bear
        healthy_provider = FakeModelProvider(snap)
        code, out, err = _run_cli(
            ["resume", run_id, "--runs-dir", str(self.runs_dir)],
            model_provider=healthy_provider,
        )
        self.assertEqual(code, 0, msg=err)
        self.assertEqual([c["role"] for c in healthy_provider.calls], ["risk"])

        # Committed once with all 9 events preserved and files exported
        run_row = store.get_run(run_id)
        self.assertEqual(run_row["status"], "COMPLETED")
        self.assertEqual(len(store.get_events(run_id)), 9)
        self.assertTrue((self.runs_dir / run_id / "report.md").is_file())
        self.assertTrue((self.runs_dir / run_id / "state.json").is_file())

    def test_review_records_decision_once_and_rejects_duplicate(self) -> None:
        session = cli.resolve_session(date(2026, 11, 27), self.after_close_utc, self.calendar)
        snap = _make_us_snapshot("NVDA", session)
        res = cli.execute_analyze(
            "NVDA",
            as_of="2026-11-27",
            review_gate=True,
            runs_dir=self.runs_dir,
            snapshot_loader=lambda t, s: snap,
            model_provider=FakeModelProvider(snap),
            calendar=self.calendar,
            now_utc=self.after_close_utc,
        )

        store = AuditStore(self.runs_dir)
        self.assertEqual(store.get_run(res.run_id)["op_status"], "PENDING_REVIEW")

        code, out, err = _run_cli(
            [
                "review",
                res.run_id,
                "--decision",
                "reject",
                "--note",
                "Need updated filing check",
                "--runs-dir",
                str(self.runs_dir),
            ]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("decision: reject", out)
        self.assertEqual(store.get_run(res.run_id)["op_status"], "COMPLETED")
        review_row = store.get_review(res.run_id)
        self.assertIsNotNone(review_row)
        self.assertEqual(review_row["decision"], "reject")
        self.assertEqual(review_row["note"], "Need updated filing check")

        # Duplicate review must fail cleanly with DUPLICATE_REVIEW
        code, out, err = _run_cli(
            [
                "review",
                res.run_id,
                "--decision",
                "approve",
                "--runs-dir",
                str(self.runs_dir),
            ]
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("DUPLICATE_REVIEW", err)


if __name__ == "__main__":
    unittest.main()
