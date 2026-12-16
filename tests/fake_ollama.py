"""A tiny HTTP server that mimics Ollama's REST API, so the real HTTP client and UI can be tested offline."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from conftest import fake_embed


def _reply(body: dict) -> dict:
    msgs = body["messages"]
    has_tool_result = any(m["role"] == "tool" for m in msgs)
    last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
    if body.get("format") == "json":
        return {"content": '{"ok": true, "issues": "", "needs_plan": false}'}
    if body.get("tools") and "calc" in last_user.lower() and not has_tool_result:
        return {"content": "", "tool_calls": [{"function": {"name": "calculator", "arguments": {"expression": "23*47 + sqrt(144)"}}}]}
    if has_tool_result:
        return {"content": "The answer is 1093."}
    return {"content": "Hello! I am a fake model."}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json({"models": [{"name": "fake-model:latest", "model": "fake-model:latest"}, {"name": "nomic-embed-text:latest", "model": "nomic-embed-text:latest"}]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        if self.path == "/api/embed":
            return self._json({"embeddings": fake_embed(body["input"])})
        if self.path != "/api/chat":
            return self._json({"error": "not found"}, 404)
        if body["model"] == "missing":
            return self._json({"error": f"model '{body['model']}' not found"}, 404)
        msg = _reply(body)
        if not body.get("stream"):
            return self._json({"message": {"role": "assistant", **msg}, "done": True, "prompt_eval_count": 10, "eval_count": 5})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        words = msg["content"].split(" ") if msg["content"] else []
        for i, w in enumerate(words):
            line = {"message": {"role": "assistant", "content": w + (" " if i < len(words) - 1 else "")}, "done": False}
            self.wfile.write((json.dumps(line) + "\n").encode())
        final = {"message": {"role": "assistant", "content": "", **({"tool_calls": msg["tool_calls"]} if "tool_calls" in msg else {})},
                 "done": True, "prompt_eval_count": 12, "eval_count": len(words)}
        self.wfile.write((json.dumps(final) + "\n").encode())


def start() -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
