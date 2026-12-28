"""Unified Vercel Python entrypoint for AlphaCouncil web demo.

Handles:
- GET / and /index.html  -> static HTML UI (public/index.html)
- GET /api/health        -> health JSON
- GET/POST /api/analyze  -> LangGraph + Pydantic + metrics + report JSON
"""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

for _var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
    os.environ[_var] = "false"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.analyze import run_demo_analysis  # noqa: E402
from api.health import health_payload  # noqa: E402

INDEX_HTML = ROOT / "public" / "index.html"


def dispatch_request(
    method: str,
    raw_path: str,
    body_bytes: bytes = b"",
) -> tuple[int, str, bytes]:
    """Pure request dispatcher returning (status_code, content_type, body_bytes)."""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"

    if method == "GET" and path in ("/", "/index.html"):
        html = INDEX_HTML.read_bytes()
        return 200, "text/html; charset=utf-8", html

    if method == "GET" and path == "/api/health":
        payload = json.dumps(health_payload(), ensure_ascii=False).encode("utf-8")
        return 200, "application/json; charset=utf-8", payload

    if path == "/api/analyze":
        if method == "GET":
            qs = parse_qs(parsed.query)
            case = (qs.get("case") or ["ok"])[0]
            raw_rounds = (qs.get("rounds") or ["2"])[0]
            try:
                rounds = int(raw_rounds)
            except ValueError:
                err = {"error": "INVALID_ROUNDS", "message": "rounds는 정수여야 합니다."}
                return 400, "application/json; charset=utf-8", json.dumps(err, ensure_ascii=False).encode("utf-8")
            code, payload = run_demo_analysis(case=case, rounds=rounds)
            return code, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8")

        if method == "POST":
            try:
                data = json.loads((body_bytes or b"{}").decode("utf-8") or "{}")
                if not isinstance(data, dict):
                    raise ValueError("JSON object required")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                err = {"error": "INVALID_JSON", "message": "올바른 JSON 요청 본문이 필요합니다."}
                return 400, "application/json; charset=utf-8", json.dumps(err, ensure_ascii=False).encode("utf-8")

            case = str(data.get("case", "ok"))
            try:
                rounds = int(data.get("rounds", 2))
            except (TypeError, ValueError):
                err = {"error": "INVALID_ROUNDS", "message": "rounds는 1 또는 2여야 합니다."}
                return 400, "application/json; charset=utf-8", json.dumps(err, ensure_ascii=False).encode("utf-8")
            code, payload = run_demo_analysis(case=case, rounds=rounds)
            return code, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8")

        err = {"error": "METHOD_NOT_ALLOWED", "message": "GET 또는 POST만 허용됩니다."}
        return 405, "application/json; charset=utf-8", json.dumps(err, ensure_ascii=False).encode("utf-8")

    err = {"error": "NOT_FOUND", "message": f"경로를 찾을 수 없습니다: {path}"}
    return 404, "application/json; charset=utf-8", json.dumps(err, ensure_ascii=False).encode("utf-8")


class handler(BaseHTTPRequestHandler):
    def _send(self, status_code: int, content_type: str, body: bytes) -> None:
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        status, ctype, body = dispatch_request("GET", self.path)
        self._send(status, ctype, body)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        status, ctype, body = dispatch_request("POST", self.path, raw_body)
        self._send(status, ctype, body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return
