"""Vercel Serverless Function: GET /api/health."""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alphacouncil.contracts import METRICS, ROLES  # noqa: E402
from src.alphacouncil.report import RENDERER_VERSION  # noqa: E402


def health_payload() -> dict:
    return {
        "ok": True,
        "service": "alphacouncil",
        "mode": "synthetic-web-demo",
        "schema_version": "1.0",
        "renderer_version": RENDERER_VERSION,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "roles": list(ROLES),
        "metrics": list(METRICS.keys()),
        "cases": ["ok", "invalid", "missing", "risk-fail"],
        "live_providers_configured": bool(
            os.environ.get("APCA_API_KEY_ID") and os.environ.get("SEC_USER_AGENT")
        ),
    }


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = json.dumps(health_payload(), ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return
