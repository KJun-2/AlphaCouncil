"""Vercel Serverless Function: GET/POST /api/analyze.

Runs the real AlphaCouncil LangGraph pipeline (`src/alphacouncil/pipeline.py`),
Pydantic wire-contract validation (`contracts.py`), deterministic metrics
(`metrics.py`), and sanitized Markdown renderer (`report.py`) statelessly.
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

for _var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
    os.environ[_var] = "false"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alphacouncil.contracts import AgentState, METRICS  # noqa: E402
from src.alphacouncil.pipeline import build  # noqa: E402
from src.alphacouncil.report import RENDERER_VERSION, ROLE_NAMES, STATUS, render_report  # noqa: E402

VALID_CASES = ("ok", "invalid", "missing", "risk-fail")


def run_demo_analysis(*, case: str = "ok", rounds: int = 2) -> tuple[int, dict]:
    if case not in VALID_CASES:
        return 400, {
            "error": "INVALID_CASE",
            "message": f"지원하지 않는 사례입니다. ({', '.join(VALID_CASES)})",
        }
    if rounds not in (1, 2):
        return 400, {
            "error": "INVALID_ROUNDS",
            "message": "토론 라운드는 1 또는 2만 허용됩니다.",
        }

    run_id = uuid.uuid4().hex
    started = time.perf_counter()
    graph = build(checkpointer=None)
    result = graph.invoke(
        {"run_id": run_id, "case": case, "max_rounds": rounds},
        config={"max_concurrency": 1},
    )
    state = AgentState.model_validate_json(result["terminal"])
    report_md = render_report(state, renderer_version=RENDERER_VERSION)
    elapsed_ms = round((time.perf_counter() - started) * 1000)

    return 200, {
        "run_id": run_id,
        "case": case,
        "rounds": rounds,
        "elapsed_ms": elapsed_ms,
        "renderer_version": RENDERER_VERSION,
        "state": json.loads(state.model_dump_json()),
        "attempts": result.get("attempts", {}),
        "report_md": report_md,
        "meta": {
            "metrics": {k: {"label": v[0], "unit": v[1]} for k, v in METRICS.items()},
            "role_names": ROLE_NAMES,
            "status_labels": STATUS,
        },
    }


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        qs = parse_qs(urlparse(self.path).query)
        case = (qs.get("case") or ["ok"])[0]
        raw_rounds = (qs.get("rounds") or ["2"])[0]
        try:
            rounds = int(raw_rounds)
        except ValueError:
            self._send_json(400, {"error": "INVALID_ROUNDS", "message": "rounds는 정수여야 합니다."})
            return
        code, payload = run_demo_analysis(case=case, rounds=rounds)
        self._send_json(code, payload)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw_body.decode("utf-8") or "{}")
            if not isinstance(data, dict):
                raise ValueError("JSON object required")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            self._send_json(400, {"error": "INVALID_JSON", "message": "올바른 JSON 요청 본문이 필요합니다."})
            return

        case = str(data.get("case", "ok"))
        try:
            rounds = int(data.get("rounds", 2))
        except (TypeError, ValueError):
            self._send_json(400, {"error": "INVALID_ROUNDS", "message": "rounds는 1 또는 2여야 합니다."})
            return
        code, payload = run_demo_analysis(case=case, rounds=rounds)
        self._send_json(code, payload)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return
