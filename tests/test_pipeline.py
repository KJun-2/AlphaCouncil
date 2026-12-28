import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from demo import history, run
from src.alphacouncil.pipeline import build


class FlowTests(unittest.TestCase):
    def test_round_cap(self):
        for count in (1, 2):
            work = build().invoke({"run_id": "demo", "max_rounds": count, "case": "ok"})
            self.assertEqual(len(work["debate"]), 2 * count)
            self.assertEqual(work["debate_round"], count)
            self.assertEqual(sum(work["attempts"].values()), 4)

    def test_invalid_analyst_has_three_attempts_and_is_excluded(self):
        work = build().invoke({"run_id": "demo", "max_rounds": 2, "case": "invalid"})
        self.assertEqual(work["attempts"]["technical"], 3)
        self.assertNotIn("technical", work["opinions"])
        self.assertIn("일부 누락", work["report"])

    def test_missing_revenue_blocks_calls(self):
        with patch("src.alphacouncil.pipeline.opinion_json") as mock:
            work = build().invoke({"run_id": "demo", "max_rounds": 2, "case": "missing"})
            mock.assert_not_called()
        self.assertEqual(work["debate"], [])
        self.assertIn("전년 매출 누락", work["report"])
        self.assertNotIn("HOLD", work["report"])

    def test_audit_roundtrip_and_abstention(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            normal = run(folder, "ok", 2)
            failed = run(folder, "risk-fail", 2)
            self.assertIsNone(failed.risk.verdict)
            self.assertEqual(failed.status, "INSUFFICIENT_EVIDENCE")
            self.assertEqual(normal.status, "COMPLETED")
            self.assertNotEqual(normal.run_id, failed.run_id)
            for state in (normal, failed):
                report = (folder / state.run_id / "report.md").read_text(encoding="utf-8")
                self.assertEqual(history(folder, state.run_id), report)
                self.assertIn(state.run_id, history(folder, None))
            with closing(sqlite3.connect(folder / "checkpoints.db")) as db:
                self.assertEqual(db.execute("SELECT count(distinct thread_id) FROM checkpoints").fetchone()[0], 2)
            with self.assertRaises(ValueError):
                history(folder, "nonexistent")
