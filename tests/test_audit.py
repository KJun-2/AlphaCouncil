"""Unit tests for AuditStore, secret redaction, atomic export, replay, and review gate."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

from src.alphacouncil.audit import REDACTED, AuditError, AuditStore, init_db, redact_secrets
from src.alphacouncil.contracts import AgentState
from src.alphacouncil.report import render

EXAMPLE_STATE_PATH = Path(__file__).resolve().parent.parent / "examples" / "state.json"


def _load_state(run_id: str = "run-001", ticker: str | None = None) -> AgentState:
    raw = json.loads(EXAMPLE_STATE_PATH.read_text(encoding="utf-8"))
    raw["run_id"] = run_id
    if ticker is not None:
        raw["snapshot"]["ticker"] = ticker
    return AgentState.model_validate_json(json.dumps(raw))


class AuditStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base_dir = Path(self._tmp.name)
        self.store = AuditStore(self.base_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_commit_export_list_and_get_run(self) -> None:
        state_demo = _load_state("run-demo-1")
        report_demo = render(state_demo)

        out_dir = self.store.commit_run(
            "run-demo-1",
            started_at="2026-11-27T19:00:00+00:00",
            state=state_demo,
            report_md=report_demo,
            profile="us-local",
            elapsed_ms=1234,
            renderer_version="1.0",
            pending_review=False,
        )

        self.assertEqual(out_dir, self.base_dir / "run-demo-1")
        self.assertEqual((out_dir / "report.md").read_text(encoding="utf-8"), report_demo)
        exported_state = AgentState.model_validate_json(
            (out_dir / "state.json").read_text(encoding="utf-8")
        )
        self.assertEqual(exported_state, state_demo)

        state_nvda = _load_state("run-nvda-1", ticker="NVDA")
        self.store.commit_run(
            "run-nvda-1",
            started_at="2026-11-28T19:00:00+00:00",
            state=state_nvda,
            report_md="# NVDA report\n",
            profile="us-local",
            elapsed_ms=2345,
        )

        all_runs = self.store.list_runs()
        self.assertEqual([r["run_id"] for r in all_runs], ["run-nvda-1", "run-demo-1"])

        nvda_runs = self.store.list_runs(ticker="NVDA")
        self.assertEqual([r["run_id"] for r in nvda_runs], ["run-nvda-1"])

        fetched = self.store.get_run("run-demo-1")
        self.assertEqual(fetched["ticker"], "DEMO")
        self.assertEqual(fetched["status"], "COMPLETED")
        self.assertEqual(fetched["verdict"], "HOLD")
        self.assertEqual(fetched["op_status"], "COMPLETED")
        self.assertEqual(fetched["report_md"], report_demo)
        self.assertIsNone(fetched["error_code"])

        with self.assertRaises(AuditError) as ctx:
            self.store.get_run("missing-run")
        self.assertEqual(ctx.exception.code, "NOT_FOUND")

    def test_duplicate_commit_raises_duplicate_run(self) -> None:
        state = _load_state("run-dup")
        report_md = render(state)

        self.store.commit_run(
            "run-dup",
            started_at="2026-11-27T19:00:00+00:00",
            state=state,
            report_md=report_md,
            profile="us-local",
            elapsed_ms=500,
        )

        with self.assertRaises(AuditError) as ctx:
            self.store.commit_run(
                "run-dup",
                started_at="2026-11-27T19:01:00+00:00",
                state=state,
                report_md=report_md,
                profile="us-local",
                elapsed_ms=600,
            )
        self.assertEqual(ctx.exception.code, "DUPLICATE_RUN")

    def test_secret_redaction_in_save_run_inputs(self) -> None:
        raw_config = {
            "profile": "us-local",
            "APCA_API_KEY_ID": "PK_SUPER_SECRET_KEY_12345",
            "APCA_API_SECRET_KEY": "SK_ULTRA_SECRET_VALUE_99999",
            "SEC_USER_AGENT": "AlphaCouncil private-owner@example.com",
            "nested": {
                "auth_token": "tok_live_abcdef",
                "Authorization": "Bearer xyz_secret",
                "db_password": "pw_do_not_leak",
                "contact_email": "ops@example.com",
                "safe_setting": "keep_me",
            },
            "headers": [
                {"User-Agent": "MySecretAgent/1.0", "Accept": "application/json"},
            ],
        }
        original_copy = json.loads(json.dumps(raw_config))

        redacted = redact_secrets(raw_config)
        self.assertEqual(raw_config, original_copy)
        self.assertEqual(redacted["APCA_API_KEY_ID"], REDACTED)
        self.assertEqual(redacted["APCA_API_SECRET_KEY"], REDACTED)
        self.assertEqual(redacted["SEC_USER_AGENT"], REDACTED)
        self.assertEqual(redacted["nested"]["auth_token"], REDACTED)
        self.assertEqual(redacted["nested"]["Authorization"], REDACTED)
        self.assertEqual(redacted["nested"]["db_password"], REDACTED)
        self.assertEqual(redacted["nested"]["contact_email"], REDACTED)
        self.assertEqual(redacted["nested"]["safe_setting"], "keep_me")
        self.assertEqual(redacted["headers"][0]["User-Agent"], REDACTED)
        self.assertEqual(redacted["headers"][0]["Accept"], "application/json")

        self.store.save_run_inputs(
            "run-sec",
            schema_version="1.0",
            config=raw_config,
            calendar_version="XNYS-2026",
            source_manifest={"px": "alpaca-iex"},
            snapshot_json='{"ticker":"DEMO"}',
        )
        # Idempotent on resume (second call must not fail or overwrite)
        self.store.save_run_inputs(
            "run-sec",
            schema_version="1.0",
            config={"profile": "changed"},
            calendar_version="XNYS-2026",
            source_manifest={"px": "changed"},
            snapshot_json='{"ticker":"OTHER"}',
        )

        stored_inputs = self.store.get_inputs("run-sec")
        self.assertIsNotNone(stored_inputs)
        assert stored_inputs is not None
        self.assertEqual(json.loads(stored_inputs["config_json"])["profile"], "us-local")

        db_bytes = self.store.db_path.read_bytes()
        for secret in (
            b"PK_SUPER_SECRET_KEY_12345",
            b"SK_ULTRA_SECRET_VALUE_99999",
            b"AlphaCouncil private-owner@example.com",
            b"tok_live_abcdef",
            b"Bearer xyz_secret",
            b"pw_do_not_leak",
            b"ops@example.com",
            b"MySecretAgent/1.0",
        ):
            self.assertNotIn(secret, db_bytes)

    def test_append_events_deduplicates_on_resume(self) -> None:
        batch_1 = [
            {
                "node": "analyst",
                "role": "fundamental",
                "round": 0,
                "attempt": 1,
                "code": "OK",
                "model": "qwen2.5:14b",
                "prompt_version": "v1",
                "latency_ms": 420,
                "input_tokens": 1100,
                "output_tokens": 310,
            },
            {
                "node": "analyst",
                "role": "technical",
                "round": 0,
                "attempt": 1,
                "code": "SCHEMA_ERROR",
                "model": "qwen2.5:14b",
                "prompt_version": "v1",
                "latency_ms": 390,
                "input_tokens": 1050,
                "output_tokens": 200,
            },
        ]
        batch_resume = [
            batch_1[1],  # duplicate from before crash
            {
                "node": "analyst",
                "role": "technical",
                "round": 0,
                "attempt": 2,
                "code": "OK",
                "model": "qwen2.5:14b",
                "prompt_version": "v1",
                "latency_ms": 410,
                "input_tokens": 1080,
                "output_tokens": 290,
            },
        ]

        added_first = self.store.append_events("run-ev", batch_1)
        added_second = self.store.append_events("run-ev", batch_resume)

        self.assertEqual(added_first, 2)
        self.assertEqual(added_second, 1)

        events = self.store.get_events("run-ev")
        self.assertEqual(len(events), 3)
        self.assertEqual(
            [(e["node"], e["role"], e["round"], e["attempt"], e["code"]) for e in events],
            [
                ("analyst", "fundamental", 0, 1, "OK"),
                ("analyst", "technical", 0, 1, "SCHEMA_ERROR"),
                ("analyst", "technical", 0, 2, "OK"),
            ],
        )

    def test_export_failure_retains_db_and_allows_retry(self) -> None:
        state = _load_state("run-export-fail")
        report_md = render(state)

        with mock.patch("src.alphacouncil.audit.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(AuditError) as ctx:
                self.store.commit_run(
                    "run-export-fail",
                    started_at="2026-11-27T20:00:00+00:00",
                    state=state,
                    report_md=report_md,
                    profile="us-local",
                    elapsed_ms=800,
                )
            self.assertEqual(ctx.exception.code, "EXPORT_FAILED")

        # DB record is intact and no partial report.md exists
        stored = self.store.get_run("run-export-fail")
        self.assertEqual(stored["report_md"], report_md)
        self.assertFalse((self.base_dir / "run-export-fail" / "report.md").exists())

        # Retry export_run_files succeeds from DB without re-running models
        exported_dir = self.store.export_run_files("run-export-fail")
        self.assertEqual(
            (exported_dir / "report.md").read_text(encoding="utf-8"),
            report_md,
        )
        self.assertEqual(
            AgentState.model_validate_json(
                (exported_dir / "state.json").read_text(encoding="utf-8")
            ),
            state,
        )

    def test_verify_replay_matches_and_detects_tampering(self) -> None:
        state = _load_state("run-replay")
        report_md = render(state)

        self.store.commit_run(
            "run-replay",
            started_at="2026-11-27T21:00:00+00:00",
            state=state,
            report_md=report_md,
            profile="us-local",
            elapsed_ms=900,
        )

        replayed_state, replayed_md = self.store.verify_replay("run-replay", render)
        self.assertEqual(replayed_state, state)
        self.assertEqual(replayed_md, report_md)

        # Alter stored report_md in DB to simulate renderer/report mismatch
        with closing(sqlite3.connect(self.store.db_path)) as db, db:
            db.execute(
                "UPDATE runs SET report_md = ? WHERE run_id = ?",
                (report_md + "\ntampered\n", "run-replay"),
            )

        with self.assertRaises(AuditError) as ctx:
            self.store.verify_replay("run-replay", render)
        self.assertEqual(ctx.exception.code, "REPLAY_MISMATCH")

    def test_record_review_once_and_reject_duplicate(self) -> None:
        state = _load_state("run-review")
        report_md = render(state)

        self.store.commit_run(
            "run-review",
            started_at="2026-11-27T22:00:00+00:00",
            state=state,
            report_md=report_md,
            profile="us-local",
            elapsed_ms=700,
            pending_review=True,
        )
        self.assertEqual(self.store.get_run("run-review")["op_status"], "PENDING_REVIEW")
        self.assertIsNone(self.store.get_review("run-review"))

        review = self.store.record_review(
            "run-review", decision="reject", note="needs manual verification"
        )
        self.assertEqual(review["run_id"], "run-review")
        self.assertEqual(review["decision"], "reject")
        self.assertEqual(review["note"], "needs manual verification")
        self.assertEqual(self.store.get_run("run-review")["op_status"], "COMPLETED")
        self.assertEqual(self.store.get_review("run-review"), review)

        with self.assertRaises(AuditError) as ctx:
            self.store.record_review("run-review", decision="approve")
        self.assertEqual(ctx.exception.code, "DUPLICATE_REVIEW")

        with self.assertRaises(AuditError) as ctx:
            self.store.record_review("nonexistent-run", decision="approve")
        self.assertEqual(ctx.exception.code, "NOT_FOUND")

    def test_record_operational_failure_and_demo_schema_upgrade(self) -> None:
        self.store.record_operational_failure(
            "run-fail-1",
            started_at="2026-11-27T23:00:00+00:00",
            ticker="NVDA",
            as_of="2026-11-27",
            profile="us-local",
            error_code="SESSION_OPEN",
            elapsed_ms=12,
        )
        row = self.store.get_run("run-fail-1")
        self.assertEqual(row["op_status"], "FAILED")
        self.assertEqual(row["error_code"], "SESSION_OPEN")
        self.assertIsNone(row["status"])

        # Verify init_db upgrades a legacy demo.py runs table cleanly
        legacy_dir = self.base_dir / "legacy"
        legacy_dir.mkdir()
        legacy_db = legacy_dir / "audit.db"
        with closing(sqlite3.connect(legacy_db)) as db, db:
            db.execute(
                """CREATE TABLE runs(
                run_id TEXT PRIMARY KEY, started_at TEXT, ticker TEXT, as_of TEXT, example TEXT,
                status TEXT, verdict TEXT, elapsed_ms INTEGER, attempts_json TEXT, state_json TEXT,
                report_md TEXT)"""
            )
        init_db(legacy_db)
        legacy_store = AuditStore(legacy_dir)
        state = _load_state("run-after-upgrade")
        legacy_store.commit_run(
            "run-after-upgrade",
            started_at="2026-11-28T00:00:00+00:00",
            state=state,
            report_md=render(state),
            profile="demo",
            elapsed_ms=50,
        )
        self.assertEqual(
            legacy_store.get_run("run-after-upgrade")["op_status"], "COMPLETED"
        )


if __name__ == "__main__":
    unittest.main()
