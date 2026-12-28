"""Offline unit tests for Vercel Python serverless API handlers."""
import json
import unittest

from api.analyze import run_demo_analysis
from api.health import health_payload
from api.index import dispatch_request


class WebApiTests(unittest.TestCase):
    def test_unified_entrypoint_dispatch(self):
        code_html, ctype_html, body_html = dispatch_request("GET", "/")
        self.assertEqual(code_html, 200)
        self.assertIn("text/html", ctype_html)
        self.assertIn(b"AlphaCouncil", body_html)

        code_h, _, body_h = dispatch_request("GET", "/api/health")
        self.assertEqual(code_h, 200)
        self.assertTrue(json.loads(body_h)["ok"])

        code_a, _, body_a = dispatch_request("POST", "/api/analyze", b'{"case":"ok","rounds":1}')
        self.assertEqual(code_a, 200)
        self.assertEqual(len(json.loads(body_a)["state"]["debate"]), 2)

        code_404, _, _ = dispatch_request("GET", "/api/unknown")
        self.assertEqual(code_404, 404)

    def test_health_payload(self):
        payload = health_payload()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(payload["cases"], ["ok", "invalid", "missing", "risk-fail"])

    def test_analyze_ok_and_rounds(self):
        code, data = run_demo_analysis(case="ok", rounds=2)
        self.assertEqual(code, 200)
        self.assertEqual(data["state"]["status"], "COMPLETED")
        self.assertEqual(data["state"]["risk"]["verdict"], "HOLD")
        self.assertEqual(len(data["state"]["debate"]), 4)
        self.assertIn("근거 대장", data["report_md"])

        code1, data1 = run_demo_analysis(case="ok", rounds=1)
        self.assertEqual(code1, 200)
        self.assertEqual(len(data1["state"]["debate"]), 2)

    def test_analyze_failure_cases(self):
        code_inv, data_inv = run_demo_analysis(case="invalid", rounds=2)
        self.assertEqual(code_inv, 200)
        self.assertEqual(data_inv["state"]["status"], "DEGRADED")

        code_mis, data_mis = run_demo_analysis(case="missing", rounds=2)
        self.assertEqual(code_mis, 200)
        self.assertEqual(data_mis["state"]["status"], "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(data_mis["state"]["risk"]["verdict"])

        code_rf, data_rf = run_demo_analysis(case="risk-fail", rounds=2)
        self.assertEqual(code_rf, 200)
        self.assertEqual(data_rf["state"]["status"], "INSUFFICIENT_EVIDENCE")

    def test_analyze_rejects_invalid_inputs(self):
        code, payload = run_demo_analysis(case="unknown", rounds=2)
        self.assertEqual(code, 400)
        self.assertEqual(payload["error"], "INVALID_CASE")

        code2, payload2 = run_demo_analysis(case="ok", rounds=3)
        self.assertEqual(code2, 400)
        self.assertEqual(payload2["error"], "INVALID_ROUNDS")


if __name__ == "__main__":
    unittest.main()
