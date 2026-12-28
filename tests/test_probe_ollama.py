"""Offline unit tests for tools/probe_ollama.py using httpx.MockTransport."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from src.alphacouncil.fixture import (
    debate_fixture,
    opinion_json,
    risk_fixture,
    snapshot_fixture,
)
from tools.probe_ollama import (
    ERR_CONNECTION_ERROR,
    ERR_MODEL_NOT_FOUND,
    ERR_NON_LOCAL_URL,
    ERR_SCHEMA_UNSUPPORTED,
    ERR_TIMEOUT,
    ERR_VALIDATION_ERROR,
    ProbeReport,
    main,
    probe_one,
    run_probes,
    validate_local_base_url,
)


def _chat_completion_response(
    content: str | None,
    *,
    prompt_tokens: int = 120,
    completion_tokens: int = 64,
) -> httpx.Response:
    body = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return httpx.Response(200, json=body)


def _valid_payloads() -> dict[str, str]:
    snap = snapshot_fixture("ok")
    side, rnd, reply_to, arg = debate_fixture()[0]
    debate_obj = {
        "side": side,
        "round": rnd,
        "reply_to": reply_to,
        "argument": arg,
    }
    return {
        "AgentOpinion": opinion_json("fundamental", snap, "ok"),
        "DebateTurn": json.dumps(debate_obj, ensure_ascii=False),
        "RiskAssessment": json.dumps(risk_fixture(), ensure_ascii=False),
    }


class ProbeOllamaTests(unittest.TestCase):
    def setUp(self):
        self.payloads = _valid_payloads()

    def test_all_three_schemas_succeed_with_valid_contract_json(self):
        recorded_requests: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), "http://127.0.0.1:11434/v1/chat/completions")
            body = json.loads(request.content.decode("utf-8"))
            recorded_requests.append(body)
            schema_name = body["response_format"]["json_schema"]["name"]
            return _chat_completion_response(self.payloads[schema_name])

        transport = httpx.MockTransport(handler)
        with httpx.Client(transport=transport) as client:
            report = run_probes(model="qwen2.5:7b", client=client)

        self.assertIsInstance(report, ProbeReport)
        self.assertEqual(report.total, 3)
        self.assertEqual(report.passed, 3)
        self.assertEqual(report.failure_rate, 0.0)
        self.assertEqual([r.kind for r in report.results], ["analyst", "debate", "risk"])
        for res in report.results:
            self.assertTrue(res.ok)
            self.assertIsNone(res.error_code)
            self.assertIsNone(res.error_detail)
            self.assertGreaterEqual(res.latency_ms, 0.0)
            self.assertEqual(res.input_tokens, 120)
            self.assertEqual(res.output_tokens, 64)

        # Verify max_tokens and structured output schema envelope
        by_name = {req["response_format"]["json_schema"]["name"]: req for req in recorded_requests}
        self.assertEqual(by_name["AgentOpinion"]["max_tokens"], 800)
        self.assertEqual(by_name["DebateTurn"]["max_tokens"], 800)
        self.assertEqual(by_name["RiskAssessment"]["max_tokens"], 1200)
        for req in recorded_requests:
            rf = req["response_format"]
            self.assertEqual(rf["type"], "json_schema")
            self.assertTrue(rf["json_schema"]["strict"])
            self.assertIsInstance(rf["json_schema"]["schema"], dict)

    def test_model_not_found_404(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                404,
                json={"error": {"message": "model 'missing:latest' not found"}},
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            report = run_probes(model="missing:latest", client=client)

        self.assertEqual(report.passed, 0)
        self.assertEqual(report.failure_rate, 1.0)
        for res in report.results:
            self.assertFalse(res.ok)
            self.assertEqual(res.error_code, ERR_MODEL_NOT_FOUND)
            self.assertIn("not found", (res.error_detail or "").lower())

    def test_timeout_classification(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out waiting for local model", request=request)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            res = probe_one("analyst", model="qwen2.5:7b", timeout_s=5, client=client)

        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, ERR_TIMEOUT)

    def test_connection_error_classification(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            res = probe_one("debate", model="qwen2.5:7b", client=client)

        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, ERR_CONNECTION_ERROR)

    def test_schema_unsupported_http_400_and_empty_content(self):
        def handler_400(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                400,
                json={"error": {"message": "response_format json_schema is not supported"}},
            )

        with httpx.Client(transport=httpx.MockTransport(handler_400)) as client:
            res = probe_one("risk", model="legacy:latest", client=client)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, ERR_SCHEMA_UNSUPPORTED)

        def handler_empty(request: httpx.Request) -> httpx.Response:
            return _chat_completion_response("   ")

        with httpx.Client(transport=httpx.MockTransport(handler_empty)) as client:
            res_empty = probe_one("analyst", model="legacy:latest", client=client)
        self.assertFalse(res_empty.ok)
        self.assertEqual(res_empty.error_code, ERR_SCHEMA_UNSUPPORTED)

    def test_validation_error_on_digits_in_prose(self):
        bad_opinion = json.loads(self.payloads["AgentOpinion"])
        bad_opinion["key_points"][0]["text"] = "매출이 15퍼센트 증가했다."

        def handler(request: httpx.Request) -> httpx.Response:
            return _chat_completion_response(json.dumps(bad_opinion, ensure_ascii=False))

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            res = probe_one("analyst", model="qwen2.5:7b", client=client)

        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, ERR_VALIDATION_ERROR)

    def test_validation_error_on_unknown_evidence_id(self):
        bad_debate = json.loads(self.payloads["DebateTurn"])
        bad_debate["argument"]["evidence_ids"] = ["nonexistent_metric"]

        def handler(request: httpx.Request) -> httpx.Response:
            return _chat_completion_response(json.dumps(bad_debate, ensure_ascii=False))

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            res = probe_one("debate", model="qwen2.5:7b", client=client)

        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, ERR_VALIDATION_ERROR)

    def test_validation_error_on_risk_unknown_scenario_evidence_id(self):
        bad_risk = json.loads(self.payloads["RiskAssessment"])
        bad_risk["scenarios"][0]["evidence_ids"] = ["bogus_id"]

        def handler(request: httpx.Request) -> httpx.Response:
            return _chat_completion_response(json.dumps(bad_risk, ensure_ascii=False))

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            res = probe_one("risk", model="qwen2.5:7b", client=client)

        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, ERR_VALIDATION_ERROR)

    def test_non_local_url_refused_without_any_http_request(self):
        called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal called
            called = True
            return _chat_completion_response(self.payloads["AgentOpinion"])

        for bad_url in (
            "https://api.openai.com/v1",
            "http://192.168.1.50:11434/v1",
            "http://0.0.0.0:11434/v1",
            "ftp://127.0.0.1:11434/v1",
        ):
            with self.subTest(bad_url=bad_url):
                with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                    report = run_probes(
                        model="qwen2.5:7b",
                        base_url=bad_url,
                        client=client,
                    )
                self.assertFalse(called)
                self.assertEqual(report.passed, 0)
                self.assertEqual(report.failure_rate, 1.0)
                for res in report.results:
                    self.assertEqual(res.error_code, ERR_NON_LOCAL_URL)

    def test_loopback_hosts_accepted(self):
        for ok_url in (
            "http://127.0.0.1:11434/v1",
            "http://localhost:11434/v1/",
            "http://[::1]:11434/v1",
        ):
            with self.subTest(ok_url=ok_url):
                normalized = validate_local_base_url(ok_url)
                self.assertFalse(normalized.endswith("/"))

    def test_cli_json_out_and_exit_code(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "probe.json"
            exit_code = main([
                "--model", "qwen2.5:7b",
                "--base-url", "https://api.openai.com/v1",
                "--json-out", str(out_path),
            ])
            self.assertEqual(exit_code, 1)
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(data["model"], "qwen2.5:7b")
            self.assertEqual(data["total"], 3)
            self.assertEqual(data["passed"], 0)
            self.assertEqual(data["failure_rate"], 1.0)
            self.assertTrue(all(r["error_code"] == ERR_NON_LOCAL_URL for r in data["results"]))

        # Verify exit code 0 when all probes succeed
        fake_report = ProbeReport(
            model="qwen2.5:7b",
            base_url="http://127.0.0.1:11434/v1",
            total=3,
            passed=3,
            failure_rate=0.0,
            results=[],
        )
        with patch("tools.probe_ollama.run_probes", return_value=fake_report):
            self.assertEqual(main(["--model", "qwen2.5:7b"]), 0)


if __name__ == "__main__":
    unittest.main()
