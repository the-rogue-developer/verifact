"""Stand-ins for Telegram (port 8081) and the VeriFact API (port 8000), for tests/test_bot_container.py.

Standard library only: it runs inside the bot image itself. It serves a fixed script of updates, records
every call, and answers GET /_log (port 8081) with what it recorded. Nothing here is a real secret: the
test passes a fake token and key in STUB_TOKEN / STUB_KEY.
"""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN, KEY = os.environ["STUB_TOKEN"], os.environ["STUB_KEY"]
USER = {"id": 987654321, "is_bot": False, "first_name": "Test"}
CHAT = {"id": 987654321, "type": "private"}
SCRIPT = [
    {"update_id": 1, "message": {"message_id": 11, "chat": CHAT, "from": USER, "text": "/start"}},
    {"update_id": 2, "message": {"message_id": 12, "chat": CHAT, "from": USER,
                                 "text": "Ranchi is the capital of Jharkhand."}},
    {"update_id": 3, "message": {"message_id": 13, "chat": CHAT, "from": USER, "photo": [{"file_id": "f"}],
                                 "caption": "Ranchi is the capital of Jharkhand."}},
]
BODY = {"request_id": "stub", "verdict": "TRUE", "confidence": 0.9, "language": "en", "note": "", "cached": False,
        "latency_ms": 5.0, "model": {}, "claims": [{
            "claim": "Ranchi is the capital of Jharkhand.", "label": "SUPPORTS", "confidence": 0.9,
            "best_evidence_id": "p1", "evidence": [{"passage_id": "p1", "title": "Ranchi",
                                                    "text": "Ranchi is the capital of Jharkhand.",
                                                    "url": "https://en.wikipedia.org/wiki/Ranchi",
                                                    "source": "wikipedia"}]}]}
LOCK = threading.Lock()
STATE = {"calls": [], "api_calls": 0, "api_key_ok": True, "bad_token": 0, "served": False}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self, status: int, body: object) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        with LOCK:
            self.answer(200, STATE)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.server.server_port == 8000:
            with LOCK:
                STATE["api_calls"] += 1
                STATE["api_key_ok"] &= self.headers.get("X-API-Key") == KEY
            return self.answer(200, BODY)
        prefix, _, method = self.path.rpartition("/")
        if prefix != f"/bot{TOKEN}":
            with LOCK:
                STATE["bad_token"] += 1
            return self.answer(401, {"ok": False, "error_code": 401, "description": "Unauthorized"})
        with LOCK:
            STATE["calls"].append({"method": method, "body": body})
        if method == "getMe":
            return self.answer(200, {"ok": True, "result": {"id": 1, "is_bot": True, "username": "stub_bot"}})
        if method == "getUpdates":
            with LOCK:
                first, STATE["served"] = not STATE["served"], True
            if first:
                return self.answer(200, {"ok": True, "result": SCRIPT})
            time.sleep(min(2, body.get("timeout", 0)))      # a short long-poll hold
            return self.answer(200, {"ok": True, "result": []})
        return self.answer(200, {"ok": True, "result": {"message_id": 500 + len(STATE["calls"])}})


def serve(ports) -> None:
    for port in ports:
        threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever, daemon=True).start()


if __name__ == "__main__":
    serve((8000, 8081))         # tests/docker/api_stub.py imports this module and serves only 8081
    print("stub ready", flush=True)
    threading.Event().wait()
