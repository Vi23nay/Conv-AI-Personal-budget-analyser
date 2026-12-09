"""Member 1: Callable HTTP API (FastAPI when installed, with stdlib HTTP server fallback)."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.orchestrator import BudgetAssistant
from shared.config import get_config

_assistant: BudgetAssistant | None = None


def get_assistant() -> BudgetAssistant:
    global _assistant
    if _assistant is None:
        _assistant = BudgetAssistant()
    return _assistant


def build_fastapi_app() -> Any:
    """Create a FastAPI ASGI app if fastapi & pydantic are installed."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    class ChatRequest(BaseModel):
        session_id: str = Field(default="api-default", min_length=1)
        message: str = Field(..., description="User conversational turn")

    class ResetRequest(BaseModel):
        session_id: str = Field(default="api-default", min_length=1)

    fastapi_app = FastAPI(
        title="Personal Budget Assistant API",
        version="1.0.0",
        description="Task-Oriented Conversational AI System (Phase I)",
    )

    @fastapi_app.get("/health")
    def health() -> dict[str, Any]:
        assistant = get_assistant()
        ok, status_msg = assistant.ensure_llm_ready()
        return {
            "status": "ok" if ok else "degraded",
            "llm_ready": ok,
            "llm_status": status_msg,
            "nlu_mode": assistant.config.nlu_mode,
            "model_id": assistant.config.model_id,
        }

    @fastapi_app.get("/profiles")
    def profiles() -> dict[str, Any]:
        return {"profiles": get_assistant().list_profiles()}

    @fastapi_app.get("/state/{session_id}")
    def state(session_id: str) -> dict[str, Any]:
        return get_assistant().get_state(session_id).to_dict()

    @fastapi_app.post("/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        assistant = get_assistant()
        ok, status_msg = assistant.ensure_llm_ready()
        if not ok:
            raise HTTPException(status_code=503, detail=f"Hybrid/LLM mode required: {status_msg}")
        return assistant.handle_turn(req.session_id, req.message).to_dict()

    @fastapi_app.post("/reset")
    def reset(req: ResetRequest) -> dict[str, Any]:
        assistant = get_assistant()
        ok, status_msg = assistant.ensure_llm_ready()
        if not ok:
            raise HTTPException(status_code=503, detail=f"Hybrid/LLM mode required: {status_msg}")
        return assistant.reset_session(req.session_id).to_dict()

    return fastapi_app


try:
    app = build_fastapi_app()
except ImportError:
    app = None


class _FallbackHandler(BaseHTTPRequestHandler):
    """Standard-library JSON REST handler when FastAPI/uvicorn are not installed."""

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        assistant = get_assistant()
        if self.path == "/health":
            ok, status_msg = assistant.ensure_llm_ready()
            self._send_json(
                200 if ok else 503,
                {
                    "status": "ok" if ok else "degraded",
                    "llm_ready": ok,
                    "llm_status": status_msg,
                    "nlu_mode": assistant.config.nlu_mode,
                    "model_id": assistant.config.model_id,
                },
            )
            return
        if self.path == "/profiles":
            self._send_json(200, {"profiles": assistant.list_profiles()})
            return
        if self.path.startswith("/state/"):
            sid = unquote(self.path[len("/state/") :])
            self._send_json(200, assistant.get_state(sid).to_dict())
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        assistant = get_assistant()
        payload = self._read_json()
        session_id = str(payload.get("session_id", "api-default"))
        if self.path in {"/chat", "/reset"}:
            ok, status_msg = assistant.ensure_llm_ready()
            if not ok:
                self._send_json(503, {"error": f"Hybrid/LLM mode required: {status_msg}"})
                return
        if self.path == "/chat":
            message = str(payload.get("message", ""))
            result = assistant.handle_turn(session_id, message)
            self._send_json(200, result.to_dict())
            return
        if self.path == "/reset":
            result = assistant.reset_session(session_id)
            self._send_json(200, result.to_dict())
            return
        self._send_json(404, {"error": "Not found"})


def run_server() -> None:
    cfg = get_config()
    ok, status_msg = get_assistant().ensure_llm_ready()
    if not ok:
        print(f"[ERROR] Hybrid/LLM mode required: {status_msg}", file=sys.stderr)
        sys.exit(1)
    if app is not None:
        import uvicorn

        uvicorn.run(app, host=cfg.api_host, port=cfg.api_port)
        return
    server = ThreadingHTTPServer((cfg.api_host, cfg.api_port), _FallbackHandler)
    print(f"Serving Personal Budget Assistant API (stdlib fallback) on http://{cfg.api_host}:{cfg.api_port}")
    server.serve_forever()


if __name__ == "__main__":
    run_server()
